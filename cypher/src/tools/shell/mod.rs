pub mod sandbox;

use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use self::sandbox::{default_runner, is_sandbox_denial, SandboxPolicy, SandboxRunner};
use super::{OutputStream, Tool, ToolContext, ToolDefinition, ToolError, ToolResponse};
use crate::config::SandboxMode;
use crate::workspace::Workspace;

static NEXT_COMMAND: AtomicU64 = AtomicU64::new(0);

const STARTUP_TIMEOUT: Duration = Duration::from_secs(30);
// How long to keep reading the other pipe after the shell closes one.
const EXIT_DRAIN: Duration = Duration::from_millis(500);
const RESET_NOTICE: &str =
    "Shell was reset to the workspace root; prior cwd, variables, and environment were lost.";
#[cfg(windows)]
const READY_COMMAND: &str = "$null";
#[cfg(not(windows))]
const READY_COMMAND: &str = ":";

pub struct Shell {
    worker: Mutex<Option<Worker>>,
    workspace: Workspace,
    timeout: Duration,
    max_timeout: Duration,
    max_output_bytes: usize,
    sandbox_mode: Arc<std::sync::RwLock<SandboxMode>>,
    sandbox_runner: Arc<dyn SandboxRunner>,
}

struct Worker {
    requests: mpsc::Sender<Request>,
    join: tokio::task::JoinHandle<()>,
}

struct Request {
    /// `None` only starts the shell.
    command: Option<String>,
    timeout: Duration,
    context: ToolContext,
    response: oneshot::Sender<Result<ToolResponse, ToolError>>,
}

struct Process {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    stderr: ChildStderr,
    #[cfg(windows)]
    job: Option<job::Job>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShellArgs {
    command: String,
    timeout: Option<u64>,
}

impl Shell {
    pub fn new(workspace: Workspace, timeout: Duration, max_output_bytes: usize) -> Self {
        Self {
            worker: Mutex::new(None),
            workspace,
            timeout,
            max_timeout: timeout,
            max_output_bytes,
            sandbox_mode: Arc::new(std::sync::RwLock::new(SandboxMode::WorkspaceWrite)),
            sandbox_runner: Arc::from(default_runner()),
        }
    }

    pub fn with_sandbox_mode(self, mode: SandboxMode) -> Self {
        *self.sandbox_mode.write().unwrap() = mode;
        self
    }

    pub fn sandbox_mode(&self) -> SandboxMode {
        *self.sandbox_mode.read().unwrap()
    }

    pub fn sandbox_mode_handle(&self) -> Arc<std::sync::RwLock<SandboxMode>> {
        Arc::clone(&self.sandbox_mode)
    }

    /// Updates the active sandbox policy and resets the persistent worker so the next command
    /// runs under the new policy.
    pub async fn set_sandbox_mode(&self, mode: SandboxMode) {
        *self.sandbox_mode.write().unwrap() = mode;
        self.shutdown().await;
    }

    /// Lets a call ask for up to `max` instead of the default timeout.
    pub fn with_max_timeout(mut self, max: Duration) -> Self {
        self.max_timeout = max.max(self.timeout);
        self
    }

    fn active_policy(&self) -> Option<SandboxPolicy> {
        let mode = *self.sandbox_mode.read().unwrap();
        SandboxPolicy::from_mode(mode, self.workspace.root().to_path_buf())
    }

    /// Starts the shell in the background so the first command does not wait for it.
    pub async fn prewarm(&self) {
        let (output, mut chunks) = mpsc::channel(8);
        let (response, reply) = oneshot::channel();
        let request = Request {
            command: None,
            timeout: self.timeout,
            context: ToolContext::new(CancellationToken::new(), output),
            response,
        };
        if self.sender().await.send(request).await.is_ok() {
            tokio::spawn(async move {
                while chunks.recv().await.is_some() {}
                let _ = reply.await;
            });
        }
    }

    pub async fn shutdown(&self) {
        if let Some(worker) = self.worker.lock().await.take() {
            drop(worker.requests);
            let _ = worker.join.await;
        }
    }

    async fn sender(&self) -> mpsc::Sender<Request> {
        let policy = self.active_policy();
        let mut state = self.worker.lock().await;
        state
            .get_or_insert_with(|| {
                let (sender, receiver) = mpsc::channel(16);
                let join = tokio::spawn(worker(
                    receiver,
                    self.workspace.clone(),
                    self.max_output_bytes,
                    policy,
                    self.sandbox_runner.clone(),
                ));
                Worker {
                    requests: sender,
                    join,
                }
            })
            .requests
            .clone()
    }
}

#[async_trait]
impl Tool for Shell {
    fn definition(&self) -> ToolDefinition {
        #[cfg(windows)]
        let (name, description) = ("pwsh", "Persistent, noninteractive PowerShell 7. Use $env:NAME and Windows paths. Working directory, variables, and environment persist across calls; timeout, cancellation, or exit resets them. Stdin is empty.");
        #[cfg(not(windows))]
        let (name, description) = ("bash", "Persistent, noninteractive Bash. Use $NAME and POSIX paths. Working directory, variables, and environment persist across calls; timeout, cancellation, or exit resets them. Stdin is /dev/null, and set -e/-u do not carry over to later calls.");
        ToolDefinition::new(
            name,
            description,
            json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Noninteractive shell command"},
                    "timeout": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": self.max_timeout.as_secs(),
                        "description": format!("Seconds before the command is stopped; default {}", self.timeout.as_secs())
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        )
    }

    fn requires_approval(&self) -> bool {
        true
    }

    async fn execute(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolResponse, ToolError> {
        let args: ShellArgs = serde_json::from_value(arguments)
            .map_err(|error| ToolError::Recoverable(format!("invalid shell arguments: {error}")))?;
        if args.command.trim().is_empty() {
            return Err(ToolError::Recoverable("command must not be empty".into()));
        }
        let timeout = match args.timeout {
            None => self.timeout,
            Some(0) => {
                return Err(ToolError::Recoverable(
                    "timeout must be at least 1 second".into(),
                ))
            }
            Some(seconds) => Duration::from_secs(seconds).min(self.max_timeout),
        };
        let policy = self.active_policy();
        let enforces_sandbox = policy.is_some() && self.sandbox_runner.enforces_os_sandbox();
        if context.escalated && enforces_sandbox {
            return run_one_off(
                &args.command,
                timeout,
                &self.workspace,
                self.max_output_bytes,
                &context,
            )
            .await;
        }
        let command_summary = args.command.clone();
        let (response, reply) = oneshot::channel();
        self.sender()
            .await
            .send(Request {
                command: Some(args.command),
                timeout,
                context,
                response,
            })
            .await
            .map_err(|_| ToolError::Fatal(anyhow!("shell worker stopped")))?;
        let result = reply.await.map_err(|_| {
            ToolError::Fatal(anyhow!("shell worker stopped before finishing the command"))
        })?;
        match result {
            Ok(response)
                if enforces_sandbox
                    && response.is_error
                    && is_sandbox_denial(&response.content, 1) =>
            {
                Err(ToolError::SandboxDenied {
                    message: response.content,
                    session_pattern: command_pattern(&command_summary),
                    summary: command_summary,
                })
            }
            other => other,
        }
    }
}

fn command_pattern(command: &str) -> String {
    shell_session_pattern("sandbox", command)
}

pub(crate) fn shell_session_pattern(prefix: &str, command: &str) -> String {
    shell_session_pattern_for(prefix, command, cfg!(windows))
}

fn is_dangerous_env_var(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "PATH"
            | "IFS"
            | "ENV"
            | "BASH_ENV"
            | "CDPATH"
            | "PROMPT_COMMAND"
            | "SHELLOPTS"
            | "BASHOPTS"
            | "CC"
            | "CXX"
            | "EDITOR"
            | "VISUAL"
            | "PAGER"
            | "BROWSER"
            | "GOFLAGS"
            | "PYTHONPATH"
            | "PYTHONSTARTUP"
            | "PYTHONHOME"
            | "NODE_OPTIONS"
            | "NODE_PATH"
            | "RUBYOPT"
            | "PERL5OPT"
            | "PERL5LIB"
            | "SSH_ASKPASS"
            | "RUSTC_WRAPPER"
            | "RUSTC_WORKSPACE_WRAPPER"
            | "CARGO_BUILD_RUSTC_WRAPPER"
            | "RUSTC"
            | "RUSTDOC"
            | "RUSTFLAGS"
            | "RUSTDOCFLAGS"
            | "CARGO_ENCODED_RUSTFLAGS"
            | "CARGO_ENCODED_RUSTDOCFLAGS"
            | "CARGO_BUILD_RUSTC"
            | "CARGO_BUILD_RUSTDOC"
            | "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"
            | "CARGO_BUILD_RUSTFLAGS"
            | "CARGO_BUILD_RUSTDOCFLAGS"
            | "NPM_CONFIG_SCRIPT_SHELL"
    ) || upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || upper.starts_with("GIT_")
        || upper.starts_with("CARGO_TARGET_")
}

fn is_exact_git_flag(arg: &str) -> bool {
    matches!(
        arg,
        "-c" | "--config-env"
            | "--exec-path"
            | "--git-dir"
            | "--work-tree"
            | "--upload-pack"
            | "--receive-pack"
    ) || arg.starts_with("-c")
        || arg.starts_with("--config-env=")
        || arg.starts_with("--exec-path=")
        || arg.starts_with("--git-dir=")
        || arg.starts_with("--work-tree=")
        || arg.starts_with("--upload-pack=")
        || arg.starts_with("--receive-pack=")
}

fn has_exact_subcommand_flag(prog_lower: &str, sub1: &str, args: &[String]) -> bool {
    for arg in args {
        if arg == "--" {
            break;
        }
        let matched = match prog_lower {
            "git" => {
                matches!(
                    arg.as_str(),
                    "--upload-pack" | "--receive-pack" | "--config-env" | "--exec-path"
                ) || arg.starts_with("--upload-pack=")
                    || arg.starts_with("--receive-pack=")
                    || arg.starts_with("--config-env=")
                    || arg.starts_with("--exec-path=")
                    || (sub1 == "clone"
                        && (matches!(arg.as_str(), "-c" | "--config")
                            || arg.starts_with("-c")
                            || arg.starts_with("--config=")))
                    || (sub1 == "rebase"
                        && (matches!(arg.as_str(), "-x" | "--exec")
                            || arg.starts_with("-x")
                            || arg.starts_with("--exec=")))
            }
            "cargo" => {
                matches!(arg.as_str(), "--config" | "-Z")
                    || arg.starts_with("--config=")
                    || arg.starts_with("-Z")
            }
            "npm" | "pnpm" | "yarn" => {
                arg == "--script-shell" || arg.starts_with("--script-shell=")
            }
            "go" => {
                matches!(arg.as_str(), "-exec" | "-toolexec")
                    || arg.starts_with("-exec=")
                    || arg.starts_with("-toolexec=")
            }
            _ => false,
        };
        if matched {
            return true;
        }
    }
    false
}

pub(crate) fn shell_session_pattern_for(prefix: &str, command: &str, powershell: bool) -> String {
    let normalized = command.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return format!("{prefix}:exact:");
    }
    if has_compound_or_meta_syntax(command, powershell) {
        return format!("{prefix}:exact:{normalized}");
    }
    let Some(tokens) = split_shell_tokens(command, powershell) else {
        return format!("{prefix}:exact:{normalized}");
    };
    let mut idx = 0usize;
    while idx < tokens.len() && is_env_assignment(&tokens[idx]) {
        let key = tokens[idx].split_once('=').map_or("", |(k, _)| k);
        if is_dangerous_env_var(key) {
            return format!("{prefix}:exact:{normalized}");
        }
        idx += 1;
    }
    if idx >= tokens.len() {
        return format!("{prefix}:exact:{normalized}");
    }
    let prog = command_basename(&tokens[idx]);
    let prog_lower = prog.to_ascii_lowercase();
    let rest = &tokens[idx + 1..];

    if matches!(
        prog_lower.as_str(),
        "sh" | "bash"
            | "zsh"
            | "dash"
            | "fish"
            | "cmd"
            | "cmd.exe"
            | "pwsh"
            | "powershell"
            | "env"
            | "sudo"
            | "doas"
            | "xargs"
            | "eval"
            | "exec"
            | "nohup"
            | "timeout"
            | "command"
            | "builtin"
            | "nice"
            | "stdbuf"
            | "time"
            | "watch"
            | "strace"
            | "ltrace"
            | "find"
            | "awk"
            | "gawk"
            | "mawk"
            | "nawk"
            | "source"
            | "."
            | "python"
            | "python3"
            | "node"
            | "ruby"
            | "perl"
            | "php"
            | "lua"
    ) {
        return format!("{prefix}:exact:{normalized}");
    }

    if matches!(
        prog_lower.as_str(),
        "git"
            | "cargo"
            | "go"
            | "npm"
            | "pnpm"
            | "yarn"
            | "bun"
            | "pip"
            | "pip3"
            | "uv"
            | "poetry"
            | "docker"
            | "podman"
            | "kubectl"
            | "gh"
            | "brew"
            | "apt"
            | "apt-get"
            | "systemctl"
            | "llamactl"
            | "rustup"
    ) {
        let mut i = 0usize;
        while i < rest.len() {
            let arg = &rest[i];
            if arg == "--" {
                i += 1;
                break;
            }
            if arg.starts_with('-') {
                if prog_lower == "git" {
                    if is_exact_git_flag(arg) {
                        return format!("{prefix}:exact:{normalized}");
                    }
                    if arg == "-C" {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    continue;
                }
                return format!("{prefix}:exact:{normalized}");
            }
            break;
        }
        let Some(sub1) = rest.get(i) else {
            return format!("{prefix}:exact:{normalized}");
        };
        if has_exact_subcommand_flag(&prog_lower, sub1, &rest[i + 1..]) {
            return format!("{prefix}:exact:{normalized}");
        }
        let needs_sub2 = (matches!(prog_lower.as_str(), "npm" | "pnpm" | "yarn" | "bun")
            && sub1 == "run")
            || (matches!(prog_lower.as_str(), "docker" | "podman") && sub1 == "compose")
            || (prog_lower == "git"
                && matches!(
                    sub1.as_str(),
                    "remote" | "stash" | "worktree" | "submodule" | "config"
                ));
        if needs_sub2 {
            if let Some(sub2) = rest[i + 1..].iter().find(|arg| !arg.starts_with('-')) {
                return format!("{prefix}:{prog_lower} {sub1} {sub2}");
            }
        }
        return format!("{prefix}:{prog_lower} {sub1}");
    }

    format!("{prefix}:{prog}")
}

fn has_compound_or_meta_syntax(command: &str, powershell: bool) -> bool {
    let escape_char = if powershell { '`' } else { '\\' };
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut chars = command.chars().peekable();
    while let Some(ch) = chars.next() {
        if escaped {
            escaped = false;
            continue;
        }
        if !in_single && ch == escape_char {
            escaped = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            continue;
        }
        if in_single {
            continue;
        }
        if (!powershell && ch == '`')
            || (ch == '$' && chars.peek() == Some(&'('))
            || (powershell && ch == '@' && chars.peek() == Some(&'('))
        {
            return true;
        }
        if in_double {
            continue;
        }
        if matches!(ch, ';' | '|' | '&' | '\n' | '\r' | '>' | '<') {
            return true;
        }
    }
    false
}

fn split_shell_tokens(command: &str, powershell: bool) -> Option<Vec<String>> {
    let escape_char = if powershell { '`' } else { '\\' };
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in command.chars() {
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if !in_single && ch == escape_char {
            escaped = true;
            in_token = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            in_token = true;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            in_token = true;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut current));
                in_token = false;
            }
            continue;
        }
        current.push(ch);
        in_token = true;
    }
    if in_single || in_double || escaped {
        return None;
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn is_env_assignment(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn command_basename(token: &str) -> &str {
    token
        .rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or(token)
}

async fn worker(
    mut requests: mpsc::Receiver<Request>,
    workspace: Workspace,
    max_output_bytes: usize,
    policy: Option<SandboxPolicy>,
    runner: Arc<dyn SandboxRunner>,
) {
    let mut process = None;
    let mut reset_notice = false;
    while let Some(request) = requests.recv().await {
        let result = run_request(
            &mut process,
            &mut reset_notice,
            &request,
            &workspace,
            max_output_bytes,
            policy.as_ref(),
            runner.as_ref(),
        )
        .await;
        let _ = request.response.send(result);
    }
    stop_shell(&mut process).await;
}

async fn run_request(
    process: &mut Option<Process>,
    reset_notice: &mut bool,
    request: &Request,
    workspace: &Workspace,
    max_output_bytes: usize,
    policy: Option<&SandboxPolicy>,
    runner: &dyn SandboxRunner,
) -> Result<ToolResponse, ToolError> {
    let context = &request.context;
    let cancelled = || ToolError::Recoverable("shell command cancelled".into());
    if context.cancellation.is_cancelled() {
        return Err(cancelled());
    }
    if process.is_none() {
        let started = tokio::select! {
            biased;
            _ = context.cancellation.cancelled() => return Err(cancelled()),
            started = start_shell(workspace, context, policy, runner) => started,
        };
        match started {
            Ok(started) => *process = Some(started),
            Err(_) if context.cancellation.is_cancelled() => return Err(cancelled()),
            Err(error) => return Err(ToolError::Fatal(error)),
        }
    }
    let Some(command) = request.command.as_deref() else {
        return Ok(ToolResponse::success(""));
    };
    let Some(shell) = process.as_mut() else {
        return Err(ToolError::Fatal(anyhow!("platform shell is not running")));
    };
    let timeout = request.timeout;
    let mut capture = Capture::new(max_output_bytes);
    let outcome = tokio::select! {
        biased;
        _ = context.cancellation.cancelled() => Err(anyhow!("shell command cancelled")),
        result = tokio::time::timeout(timeout, run_command(shell, command, context, &mut capture)) => {
            result.unwrap_or_else(|_| Err(anyhow!("shell command timed out after {} seconds", timeout.as_secs())))
        }
    };
    match outcome {
        Ok(status) => {
            let mut content = format!("exit code: {status}\n{}", capture.render());
            if std::mem::take(reset_notice) {
                content = format!("{RESET_NOTICE}\n{content}");
            }
            Ok(ToolResponse {
                content,
                is_error: status != 0,
                diff: None,
            })
        }
        Err(error) => {
            stop_shell(process).await;
            *reset_notice = true;
            let mut message = format!("{error:#}; shell reset to workspace root");
            if !capture.is_empty() {
                message = format!("{message}\n{}", capture.render());
            }
            Err(ToolError::Recoverable(message))
        }
    }
}

async fn start_shell(
    workspace: &Workspace,
    context: &ToolContext,
    policy: Option<&SandboxPolicy>,
    runner: &dyn SandboxRunner,
) -> Result<Process> {
    #[cfg(windows)]
    let (program, args): (&str, [&str; 4]) = (
        "pwsh",
        ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command"],
    );
    #[cfg(windows)]
    let args = [args[0], args[1], args[2], args[3], "-"];
    #[cfg(not(windows))]
    let (program, args) = ("bash", ["--noprofile", "--norc"]);

    let mut command = match policy {
        Some(policy) => runner.command(program, &args, policy)?,
        None => {
            let mut cmd = Command::new(program);
            cmd.args(args);
            cmd
        }
    };
    command
        .current_dir(workspace.root())
        .env_remove("CYPHER_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // A hidden console keeps the shell's children from drawing on the TUI or receiving its Ctrl-C.
    #[cfg(windows)]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    // SAFETY: setsid is async-signal-safe; a new session has no controlling terminal to steal.
    #[cfg(unix)]
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
    let mut child = command
        .spawn()
        .context("cannot start platform shell (install pwsh on Windows or Bash on Unix)")?;
    #[cfg(windows)]
    let job = child
        .raw_handle()
        .and_then(|handle| job::Job::assign(handle).ok());
    let mut process = Process {
        stdin: child.stdin.take().context("shell stdin unavailable")?,
        stdout: child.stdout.take().context("shell stdout unavailable")?,
        stderr: child.stderr.take().context("shell stderr unavailable")?,
        child,
        #[cfg(windows)]
        job,
    };
    // A no-op round trip keeps shell startup out of the first command's timeout.
    let mut capture = Capture::new(0);
    let error = match tokio::time::timeout(
        STARTUP_TIMEOUT,
        run_command(&mut process, READY_COMMAND, context, &mut capture),
    )
    .await
    {
        Ok(Ok(0)) => return Ok(process),
        Ok(Ok(status)) => anyhow!("platform shell startup check exited with status {status}"),
        Ok(Err(error)) => error.context("platform shell failed its startup check"),
        Err(_) => anyhow!(
            "platform shell did not start within {} seconds",
            STARTUP_TIMEOUT.as_secs()
        ),
    };
    stop_shell(&mut Some(process)).await;
    Err(error)
}

/// Executes an approved escalated command in an isolated, unsandboxed one-off process so the
/// persistent sandboxed worker stays confined.
#[cfg(unix)]
struct ProcessGroupGuard {
    pid: Option<libc::pid_t>,
}

#[cfg(unix)]
impl ProcessGroupGuard {
    fn new(pid: Option<u32>) -> Self {
        Self {
            pid: pid
                .and_then(|p| libc::pid_t::try_from(p).ok())
                .filter(|&p| p > 0),
        }
    }

    fn terminate(&mut self) {
        if let Some(pid) = self.pid.take() {
            // SAFETY: child was spawned with setsid(), so -pid targets its process group.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
    }

    fn disarm(&mut self) {
        self.pid = None;
    }
}

#[cfg(unix)]
impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

async fn run_one_off(
    shell_command: &str,
    timeout: Duration,
    workspace: &Workspace,
    max_output_bytes: usize,
    context: &ToolContext,
) -> Result<ToolResponse, ToolError> {
    if context.cancellation.is_cancelled() {
        return Err(ToolError::Recoverable("shell command cancelled".into()));
    }
    #[cfg(windows)]
    let mut command = {
        let mut cmd = Command::new("pwsh");
        cmd.args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            shell_command,
        ]);
        cmd
    };
    #[cfg(not(windows))]
    let mut command = {
        let mut cmd = Command::new("bash");
        cmd.args(["--noprofile", "--norc", "-c", shell_command]);
        cmd
    };
    command
        .current_dir(workspace.root())
        .env_remove("CYPHER_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    #[cfg(unix)]
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
    let mut child = command.spawn().map_err(|error| {
        ToolError::Fatal(anyhow::Error::new(error).context("cannot start escalated shell"))
    })?;
    // Declared after `child` so dropping this future terminates the process group before `child` is reaped.
    #[cfg(unix)]
    let mut pgid_guard = ProcessGroupGuard::new(child.id());
    #[cfg(windows)]
    let job = child
        .raw_handle()
        .and_then(|handle| job::Job::assign(handle).ok());
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| ToolError::Fatal(anyhow!("escalated shell stdout unavailable")))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| ToolError::Fatal(anyhow!("escalated shell stderr unavailable")))?;

    let mut capture = Capture::new(max_output_bytes);
    let drain = async {
        let mut out_buf = [0u8; 4096];
        let mut err_buf = [0u8; 4096];
        let mut out_done = false;
        let mut err_done = false;
        let mut out_utf8 = Utf8Decoder::default();
        let mut err_utf8 = Utf8Decoder::default();
        while !out_done || !err_done {
            tokio::select! {
                read = stdout.read(&mut out_buf), if !out_done => {
                    let n = read.context("cannot read escalated stdout")?;
                    if n == 0 {
                        out_done = true;
                        let tail = out_utf8.finish();
                        capture.send(tail, OutputStream::Stdout, context).await?;
                    } else {
                        let text = out_utf8.decode(&out_buf[..n]);
                        capture.send(text, OutputStream::Stdout, context).await?;
                    }
                }
                read = stderr.read(&mut err_buf), if !err_done => {
                    let n = read.context("cannot read escalated stderr")?;
                    if n == 0 {
                        err_done = true;
                        let tail = err_utf8.finish();
                        capture.send(tail, OutputStream::Stderr, context).await?;
                    } else {
                        let text = err_utf8.decode(&err_buf[..n]);
                        capture.send(text, OutputStream::Stderr, context).await?;
                    }
                }
            }
        }
        let status = child
            .wait()
            .await
            .context("cannot wait on escalated shell")?;
        Ok::<i32, anyhow::Error>(status.code().unwrap_or(1))
    };

    let outcome = tokio::select! {
        biased;
        _ = context.cancellation.cancelled() => Err(anyhow!("shell command cancelled")),
        result = tokio::time::timeout(timeout, drain) => {
            result.unwrap_or_else(|_| Err(anyhow!("shell command timed out after {} seconds", timeout.as_secs())))
        }
    };

    match outcome {
        Ok(status) => {
            #[cfg(unix)]
            pgid_guard.disarm();
            Ok(ToolResponse {
                content: format!("exit code: {status}\n{}", capture.render()),
                is_error: status != 0,
                diff: None,
            })
        }
        Err(error) => {
            #[cfg(windows)]
            if let Some(job) = &job {
                job.terminate();
            }
            #[cfg(unix)]
            pgid_guard.terminate();
            let _ = child.kill().await;
            let mut msg = format!("{error:#}");
            if !capture.is_empty() {
                msg = format!("{msg}\n{}", capture.render());
            }
            Err(ToolError::Recoverable(msg))
        }
    }
}

#[derive(Default)]
struct Utf8Decoder {
    pending: Vec<u8>,
}

impl Utf8Decoder {
    fn decode(&mut self, bytes: &[u8]) -> String {
        if self.pending.is_empty() {
            return match std::str::from_utf8(bytes) {
                Ok(text) => text.to_owned(),
                Err(error) if error.error_len().is_none() => {
                    let valid = error.valid_up_to();
                    self.pending.extend_from_slice(&bytes[valid..]);
                    String::from_utf8_lossy(&bytes[..valid]).into_owned()
                }
                Err(_) => String::from_utf8_lossy(bytes).into_owned(),
            };
        }
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(text) => {
                let out = text.to_owned();
                self.pending.clear();
                out
            }
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }

    fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

async fn stop_shell(process: &mut Option<Process>) {
    let Some(mut shell) = process.take() else {
        return;
    };
    #[cfg(windows)]
    if let Some(job) = &shell.job {
        job.terminate();
    } else if let Some(pid) = shell.child.id() {
        let _ = tokio::time::timeout(
            Duration::from_secs(3),
            Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status(),
        )
        .await;
    }
    // SAFETY: this only signals the shell's own process group.
    #[cfg(unix)]
    if let Some(pid) = shell.child.id() {
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
        }
    }
    let _ = shell.child.kill().await;
}

async fn run_command(
    shell: &mut Process,
    command: &str,
    context: &ToolContext,
    capture: &mut Capture,
) -> Result<i32> {
    let serial = NEXT_COMMAND.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let token = format!("{stamp:x}_{serial:x}_{}", std::process::id());
    let stdout_marker = format!("\x1eCYPHER_{token}_OUT:").into_bytes();
    let stderr_marker = format!("\x1eCYPHER_{token}_ERR\x1f").into_bytes();
    let script = script_for(command, &token);
    shell
        .stdin
        .write_all(script.as_bytes())
        .await
        .context("shell stdin closed")?;
    shell
        .stdin
        .flush()
        .await
        .context("cannot flush shell command")?;

    let mut stdout = Framer::new(stdout_marker, true);
    let mut stderr = Framer::new(stderr_marker, false);
    let mut out_buffer = [0; 4096];
    let mut err_buffer = [0; 4096];
    let mut closed_at: Option<Instant> = None;
    while !stdout.done || !stderr.done {
        let drain_until = closed_at.map(|closed| closed + EXIT_DRAIN);
        tokio::select! {
            read = shell.stdout.read(&mut out_buffer), if !stdout.done => {
                let length = read.context("cannot read shell stdout")?;
                let text = if length == 0 {
                    closed_at.get_or_insert_with(Instant::now);
                    stdout.finish()
                } else {
                    stdout.feed(&out_buffer[..length])?
                };
                capture.send(text, OutputStream::Stdout, context).await?;
            }
            read = shell.stderr.read(&mut err_buffer), if !stderr.done => {
                let length = read.context("cannot read shell stderr")?;
                let text = if length == 0 {
                    closed_at.get_or_insert_with(Instant::now);
                    stderr.finish()
                } else {
                    stderr.feed(&err_buffer[..length])?
                };
                capture.send(text, OutputStream::Stderr, context).await?;
            }
            () = async move {
                match drain_until {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            } => break,
        }
    }
    if closed_at.is_some() {
        let status = tokio::time::timeout(EXIT_DRAIN, shell.child.wait())
            .await
            .ok()
            .and_then(Result::ok)
            .and_then(|status| status.code());
        return Err(match status {
            Some(code) => anyhow!("shell exited with status {code} before the command finished"),
            None => anyhow!("shell exited before the command finished"),
        });
    }
    stdout.status.context("shell omitted the exit status")
}

struct Framer {
    marker: Vec<u8>,
    has_status: bool,
    pending: Vec<u8>,
    utf8: Vec<u8>,
    done: bool,
    status: Option<i32>,
}

impl Framer {
    fn new(marker: Vec<u8>, has_status: bool) -> Self {
        Self {
            marker,
            has_status,
            pending: Vec::new(),
            utf8: Vec::new(),
            done: false,
            status: None,
        }
    }

    fn feed(&mut self, bytes: &[u8]) -> Result<String> {
        // Most reads hold nothing back and contain no marker byte, so they skip the pending buffer.
        if self.pending.is_empty() && !bytes.contains(&self.marker[0]) {
            return Ok(self.decode(bytes));
        }
        self.pending.extend_from_slice(bytes);
        if let Some(start) = self
            .pending
            .windows(self.marker.len())
            .position(|part| part == self.marker)
        {
            let marker_end = start + self.marker.len();
            let frame_end = if self.has_status {
                self.pending[marker_end..]
                    .iter()
                    .position(|byte| *byte == 0x1f)
                    .map(|offset| marker_end + offset + 1)
            } else {
                Some(marker_end)
            };
            let visible = self.pending[..start].to_vec();
            if let Some(end) = frame_end {
                if self.has_status {
                    self.status = Some(
                        std::str::from_utf8(&self.pending[marker_end..end - 1])
                            .context("invalid shell exit status")?
                            .parse()
                            .context("invalid shell exit code")?,
                    );
                }
                self.done = true;
                self.pending.clear();
            } else {
                self.pending.drain(..start);
            }
            return Ok(self.decode(&visible));
        }
        // Hold back only a suffix that could be the start of a marker split across reads.
        let keep = (1..self.marker.len())
            .rev()
            .find(|&length| self.pending.ends_with(&self.marker[..length]))
            .unwrap_or(0);
        let visible: Vec<u8> = self.pending.drain(..self.pending.len() - keep).collect();
        Ok(self.decode(&visible))
    }

    fn finish(&mut self) -> String {
        self.done = true;
        let mut rest = std::mem::take(&mut self.utf8);
        rest.append(&mut self.pending);
        String::from_utf8_lossy(&rest).into_owned()
    }

    fn decode(&mut self, bytes: &[u8]) -> String {
        if self.utf8.is_empty() {
            return match std::str::from_utf8(bytes) {
                Ok(text) => text.to_owned(),
                Err(error) if error.error_len().is_none() => {
                    let valid = error.valid_up_to();
                    self.utf8.extend_from_slice(&bytes[valid..]);
                    String::from_utf8_lossy(&bytes[..valid]).into_owned()
                }
                Err(_) => String::from_utf8_lossy(bytes).into_owned(),
            };
        }
        self.utf8.extend_from_slice(bytes);
        match std::str::from_utf8(&self.utf8) {
            Ok(text) => {
                let output = text.to_owned();
                self.utf8.clear();
                output
            }
            Err(error) if error.error_len().is_none() => {
                let valid = error.valid_up_to();
                let output = String::from_utf8_lossy(&self.utf8[..valid]).into_owned();
                self.utf8.drain(..valid);
                output
            }
            Err(_) => {
                let output = String::from_utf8_lossy(&self.utf8).into_owned();
                self.utf8.clear();
                output
            }
        }
    }
}

/// Model-facing output: a head shared by both streams plus the latest tail of each stream.
struct Capture {
    stdout: Retained,
    stderr: Retained,
    head_room: usize,
    tail_max: usize,
}

#[derive(Default)]
struct Retained {
    head: String,
    tail: String,
    omitted: usize,
}

impl Capture {
    fn new(max: usize) -> Self {
        Self {
            stdout: Retained::default(),
            stderr: Retained::default(),
            head_room: max / 2,
            tail_max: max / 4,
        }
    }

    async fn send(
        &mut self,
        text: String,
        stream: OutputStream,
        context: &ToolContext,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let retained = match stream {
            OutputStream::Stdout => &mut self.stdout,
            OutputStream::Stderr => &mut self.stderr,
        };
        retained.push(&text, &mut self.head_room, self.tail_max);
        context
            .emit(stream, text)
            .await
            .context("cannot stream shell output")
    }

    fn is_empty(&self) -> bool {
        self.stdout.is_empty() && self.stderr.is_empty()
    }

    fn render(&mut self) -> String {
        let stdout = self.stdout.render(self.tail_max);
        let stderr = self.stderr.render(self.tail_max);
        let notice = if self.stdout.omitted + self.stderr.omitted > 0 {
            "\n[output truncated]"
        } else {
            ""
        };
        format!("stdout:\n{stdout}\nstderr:\n{stderr}{notice}")
    }
}

impl Retained {
    fn push(&mut self, text: &str, head_room: &mut usize, tail_max: usize) {
        let mut rest = text;
        if self.tail.is_empty() && self.omitted == 0 {
            let mut end = rest.len().min(*head_room);
            while !rest.is_char_boundary(end) {
                end -= 1;
            }
            self.head.push_str(&rest[..end]);
            *head_room -= end;
            rest = &rest[end..];
        }
        self.tail.push_str(rest);
        // Trimming only past twice the limit keeps appends amortized O(1).
        if self.tail.len() > tail_max.saturating_mul(2) {
            self.trim(tail_max);
        }
    }

    fn trim(&mut self, tail_max: usize) {
        if self.tail.len() > tail_max {
            let mut cut = self.tail.len() - tail_max;
            while !self.tail.is_char_boundary(cut) {
                cut += 1;
            }
            self.tail.drain(..cut);
            self.omitted += cut;
        }
    }

    fn is_empty(&self) -> bool {
        self.head.is_empty() && self.tail.is_empty() && self.omitted == 0
    }

    fn render(&mut self, tail_max: usize) -> String {
        self.trim(tail_max);
        if self.omitted == 0 {
            format!("{}{}", self.head, self.tail)
        } else {
            format!(
                "{}\n[... {} bytes omitted ...]\n{}",
                self.head, self.omitted, self.tail
            )
        }
    }
}

#[cfg(windows)]
mod job {
    use std::io;
    use std::os::windows::io::RawHandle;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// Holds the shell and every process it starts; closing it kills them all, orphans included.
    pub struct Job(HANDLE);

    // SAFETY: a job handle may be used and closed from any thread.
    unsafe impl Send for Job {}

    impl Job {
        pub fn assign(process: RawHandle) -> io::Result<Self> {
            // SAFETY: null arguments request an unnamed job with default security.
            let job = Job(unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) });
            if job.0.is_null() {
                return Err(io::Error::last_os_error());
            }
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: the pointer and size describe `limits`, which outlives the call.
            let limited = unsafe {
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&limits).cast(),
                    std::mem::size_of_val(&limits) as u32,
                )
            };
            // SAFETY: both handles are valid for the duration of the call.
            if limited == 0 || unsafe { AssignProcessToJobObject(job.0, process) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(job)
        }

        pub fn terminate(&self) {
            // SAFETY: the handle stays valid until drop.
            unsafe { TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: the handle came from CreateJobObjectW and is closed exactly once.
                unsafe { CloseHandle(self.0) };
            }
        }
    }
}

// Dot-sourcing keeps variables; the appended line records $? after the command's last statement,
// and Out-Default flushes formatted output before the markers are written.
#[cfg(windows)]
fn script_for(command: &str, token: &str) -> String {
    let hex: String = format!("{command}\n$global:__cypher_ok = $?")
        .bytes()
        .map(|byte| format!("{byte:02X}"))
        .collect();
    format!(
        "try {{ [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false) }} catch {{ }}; \
         $global:LASTEXITCODE = $null; $global:__cypher_ok = $true; \
         try {{ . ([ScriptBlock]::Create([Text.Encoding]::UTF8.GetString([Convert]::FromHexString('{hex}')))) | Out-Default; \
         $__cypher_status = if ($global:LASTEXITCODE) {{ $global:LASTEXITCODE }} elseif ($global:__cypher_ok) {{ 0 }} else {{ 1 }} }} \
         catch {{ [Console]::Error.WriteLine($_.ToString()); $__cypher_status = 1 }}; \
         [Console]::Error.Write([char]30); [Console]::Error.Write('CYPHER_{token}_ERR'); [Console]::Error.Write([char]31); [Console]::Error.Flush(); \
         [Console]::Out.Write([char]30); [Console]::Out.Write('CYPHER_{token}_OUT:'); [Console]::Out.Write($__cypher_status); [Console]::Out.Write([char]31); [Console]::Out.Flush()\n"
    )
}

// Empty stdin keeps commands from consuming this protocol; errexit and nounset must not outlive a call.
#[cfg(not(windows))]
fn script_for(command: &str, token: &str) -> String {
    let quoted = command.replace('\'', "'\\''");
    format!("eval '{quoted}' </dev/null\n__cypher_status=$?; set +eu\nprintf '\\036CYPHER_{token}_ERR\\037' >&2\nprintf '\\036CYPHER_{token}_OUT:%s\\037' \"$__cypher_status\"\n")
}

#[cfg(test)]
mod tests {
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::test_support::TempWorkspace;

    async fn call(shell: &Shell, command: &str) -> (ToolResponse, Vec<super::super::ToolOutput>) {
        let (output, mut chunks) = mpsc::channel(32);
        let response = shell
            .execute(
                json!({"command":command}),
                ToolContext::new(CancellationToken::new(), output),
            )
            .await;
        let response = match response {
            Ok(response) => response,
            Err(ToolError::Recoverable(message)) => {
                let mut observed = Vec::new();
                while let Ok(chunk) = chunks.try_recv() {
                    observed.push(chunk);
                }
                panic!("shell call failed: {message}; streamed chunks: {observed:?}");
            }
            Err(ToolError::SandboxDenied { message, .. })
            | Err(ToolError::ApprovalRequired { message, .. }) => {
                panic!("shell call denied by sandbox/approval: {message}");
            }
            Err(ToolError::Fatal(error)) => panic!("shell call failed: {error:#}"),
        };
        let mut received = Vec::new();
        while let Ok(chunk) = chunks.try_recv() {
            received.push(chunk);
        }
        (response, received)
    }

    #[tokio::test]
    async fn retains_state_and_separates_stdout_from_stderr() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        #[cfg(windows)]
        let setup = "$env:CYPHER_TEST_STATE = 'retained'; Set-Location $env:TEMP; [Console]::Error.WriteLine('error-data'); Write-Output 'output-data'";
        #[cfg(not(windows))]
        let setup = "export CYPHER_TEST_STATE=retained; cd /tmp; printf 'error-data\\n' >&2; printf 'output-data\\n'";
        let (first, chunks) = call(&shell, setup).await;
        assert!(first.content.contains("exit code: 0"), "{}", first.content);
        assert!(first.content.contains("output-data"));
        assert!(first.content.contains("error-data"));
        assert!(chunks.iter().any(
            |chunk| chunk.stream == OutputStream::Stdout && chunk.chunk.contains("output-data")
        ));
        assert!(chunks.iter().any(
            |chunk| chunk.stream == OutputStream::Stderr && chunk.chunk.contains("error-data")
        ));
        #[cfg(windows)]
        let check = "Write-Output $env:CYPHER_TEST_STATE; Write-Output (Get-Location).Path";
        #[cfg(not(windows))]
        let check = "printf '%s\\n' \"$CYPHER_TEST_STATE\" \"$PWD\"";
        let (second, _) = call(&shell, check).await;
        assert!(second.content.contains("retained"), "{}", second.content);
        #[cfg(windows)]
        let temp_dir = std::env::temp_dir();
        #[cfg(not(windows))]
        let temp_dir = std::path::PathBuf::from("/tmp");
        assert!(
            second.content.contains(
                temp_dir
                    .to_str()
                    .unwrap()
                    .trim_end_matches(std::path::MAIN_SEPARATOR)
            ),
            "{}",
            second.content
        );
    }

    #[tokio::test]
    async fn bounds_results_drains_output_and_recovers_from_nonzero_exit() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            48,
        );
        #[cfg(windows)]
        let noisy = "[Console]::Out.WriteLine('CYPHER_fake_OUT:0'); [Console]::Out.WriteLine(('o' * 180)); [Console]::Error.WriteLine(('e' * 180)); cmd /c exit 7";
        #[cfg(not(windows))]
        let noisy =
            "printf 'CYPHER_fake_OUT:0\\n'; printf '%0180d\\n' 0; printf '%0180d\\n' 1 >&2; false";
        let (response, chunks) = call(&shell, noisy).await;
        assert!(response.is_error);
        #[cfg(windows)]
        assert!(
            response.content.contains("exit code: 7"),
            "{}",
            response.content
        );
        #[cfg(not(windows))]
        assert!(
            response.content.contains("exit code: 1"),
            "{}",
            response.content
        );
        assert!(response.content.contains("[output truncated]"));
        assert!(!response.content.contains("o".repeat(180).as_str()));
        assert!(chunks
            .iter()
            .any(|chunk| chunk.stream == OutputStream::Stdout
                && chunk.chunk.contains("CYPHER_fake_OUT:0")));
        assert!(chunks
            .iter()
            .any(|chunk| chunk.stream == OutputStream::Stderr && !chunk.chunk.is_empty()));
        let (next, _) = call(&shell, "echo following").await;
        assert!(next.content.contains("exit code: 0"), "{}", next.content);
        assert!(next.content.contains("following"));
    }

    #[tokio::test]
    async fn drains_large_stdout_and_stderr_without_resetting_the_shell() {
        let temp = TempWorkspace::new();
        let shell = std::sync::Arc::new(Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(20),
            64,
        ));
        let (output, mut chunks) = mpsc::channel(4);
        #[cfg(windows)]
        let command = "[Console]::Out.Write(('x' * 262144)); [Console]::Error.Write(('y' * 262144)); [Console]::Out.WriteLine('OUT-END'); [Console]::Error.WriteLine('ERR-END')";
        #[cfg(not(windows))]
        let command = "printf '%*s' 262144 '' | tr ' ' x; printf '%*s' 262144 '' | tr ' ' y >&2; printf 'OUT-END\\n'; printf 'ERR-END\\n' >&2";
        let active = tokio::spawn({
            let shell = shell.clone();
            async move {
                shell
                    .execute(
                        json!({"command":command}),
                        ToolContext::new(CancellationToken::new(), output),
                    )
                    .await
            }
        });

        let (response, stdout_bytes, stderr_bytes, stdout_end, stderr_end) =
            tokio::time::timeout(Duration::from_secs(15), async {
                let mut stdout_bytes = 0;
                let mut stderr_bytes = 0;
                let mut stdout_end = false;
                let mut stderr_end = false;
                while let Some(chunk) = chunks.recv().await {
                    match chunk.stream {
                        OutputStream::Stdout => {
                            stdout_bytes += chunk.chunk.len();
                            stdout_end |= chunk.chunk.contains("OUT-END");
                        }
                        OutputStream::Stderr => {
                            stderr_bytes += chunk.chunk.len();
                            stderr_end |= chunk.chunk.contains("ERR-END");
                        }
                    }
                }
                let response = match active.await.unwrap() {
                    Ok(response) => response,
                    Err(ToolError::Recoverable(message)) => panic!("shell call failed: {message}"),
                    Err(ToolError::SandboxDenied { message, .. })
                    | Err(ToolError::ApprovalRequired { message, .. }) => {
                        panic!("shell call denied: {message}")
                    }
                    Err(ToolError::Fatal(error)) => panic!("shell call failed: {error:#}"),
                };
                (response, stdout_bytes, stderr_bytes, stdout_end, stderr_end)
            })
            .await
            .unwrap();

        assert!(
            stdout_bytes >= 262144,
            "received {stdout_bytes} stdout bytes"
        );
        assert!(
            stderr_bytes >= 262144,
            "received {stderr_bytes} stderr bytes"
        );
        assert!(stdout_end && stderr_end);
        assert!(!response.is_error, "{}", response.content);
        assert!(response.content.contains("[output truncated]"));
        #[cfg(windows)]
        let check = "Write-Output 'after large output'";
        #[cfg(not(windows))]
        let check = "printf 'after large output\\n'";
        let (next, _) = call(&shell, check).await;
        assert!(
            next.content.contains("after large output"),
            "{}",
            next.content
        );
        assert!(!next.content.contains("Shell was reset"));
        shell.shutdown().await;
    }

    #[tokio::test]
    async fn timeout_resets_cwd_and_environment() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(2),
            1024,
        );
        #[cfg(windows)]
        let blocked = "$env:CYPHER_TEST_STATE='lost'; Set-Location $env:TEMP; Write-Output 'partial-before-timeout'; [Threading.ManualResetEventSlim]::new($false).Wait()";
        #[cfg(not(windows))]
        let blocked = "export CYPHER_TEST_STATE=lost; cd /tmp; echo partial-before-timeout; tail -f /dev/null";
        let (output, _chunks) = mpsc::channel(8);
        let result = shell
            .execute(
                json!({"command":blocked}),
                ToolContext::new(CancellationToken::new(), output),
            )
            .await;
        assert!(
            matches!(&result, Err(ToolError::Recoverable(message)) if message.contains("timed out") && message.contains("reset") && message.contains("partial-before-timeout")),
            "{result:?}"
        );
        #[cfg(windows)]
        let check = "Write-Output (Get-Location).Path; Write-Output $env:CYPHER_TEST_STATE";
        #[cfg(not(windows))]
        let check = "printf '%s\\n' \"$PWD\" \"$CYPHER_TEST_STATE\"";
        let (next, _) = call(&shell, check).await;
        assert!(next.content.contains("Shell was reset"));
        assert!(next
            .content
            .contains(&temp.0.file_name().unwrap().to_string_lossy().to_string()));
        let stdout = next
            .content
            .split("\nstdout:\n")
            .nth(1)
            .unwrap()
            .split("\nstderr:\n")
            .next()
            .unwrap();
        assert!(!stdout.contains("lost"));
    }

    #[tokio::test]
    async fn cancellation_resets_an_active_shell() {
        let temp = TempWorkspace::new();
        let shell = std::sync::Arc::new(Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        ));
        let cancellation = CancellationToken::new();
        let (output, mut chunks) = mpsc::channel(8);
        #[cfg(windows)]
        let command = "[Console]::Out.WriteLine('READY:' + ('x' * 180)); [Threading.ManualResetEventSlim]::new($false).Wait()";
        #[cfg(not(windows))]
        let command = "printf 'READY:%0200d\\n' 0; tail -f /dev/null";
        let active = tokio::spawn({
            let shell = shell.clone();
            let cancellation = cancellation.clone();
            async move {
                shell
                    .execute(
                        json!({"command":command}),
                        ToolContext::new(cancellation, output),
                    )
                    .await
            }
        });
        let chunk = tokio::time::timeout(Duration::from_secs(4), chunks.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(chunk.chunk.contains("READY:"));
        cancellation.cancel();
        let result = tokio::time::timeout(Duration::from_secs(6), active)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result, Err(ToolError::Recoverable(message)) if message.contains("cancelled"))
        );
        let (next, _) = call(&shell, "echo recovered").await;
        assert!(next.content.contains("Shell was reset"));
        assert!(next.content.contains("recovered"));
    }

    #[tokio::test]
    async fn explicit_exit_restarts_the_shell_on_the_next_call() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        let (output, _chunks) = mpsc::channel(8);
        #[cfg(windows)]
        let command = "[Console]::Out.WriteLine('before-exit'); exit 4";
        #[cfg(not(windows))]
        let command = "echo before-exit; exit 4";
        let result = shell
            .execute(
                json!({"command":command}),
                ToolContext::new(CancellationToken::new(), output),
            )
            .await;
        assert!(
            matches!(&result, Err(ToolError::Recoverable(message)) if message.contains("shell exited with status 4") && message.contains("reset") && message.contains("before-exit")),
            "{result:?}"
        );
        let (next, _) = call(&shell, "echo restarted").await;
        assert!(next.content.contains("Shell was reset"));
        assert!(next.content.contains("restarted"));
    }

    #[tokio::test]
    async fn worker_resets_after_the_caller_stops_waiting() {
        let temp = TempWorkspace::new();
        let shell = std::sync::Arc::new(Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        ));
        let cancellation = CancellationToken::new();
        let (output, mut chunks) = mpsc::channel(8);
        #[cfg(windows)]
        let command = "[Console]::Out.WriteLine('READY:' + ('x' * 180)); [Threading.ManualResetEventSlim]::new($false).Wait()";
        #[cfg(not(windows))]
        let command = "printf 'READY:%0200d\\n' 0; tail -f /dev/null";
        let active = tokio::spawn({
            let shell = shell.clone();
            let cancellation = cancellation.clone();
            async move {
                shell
                    .execute(
                        json!({"command":command}),
                        ToolContext::new(cancellation, output),
                    )
                    .await
            }
        });
        let chunk = tokio::time::timeout(Duration::from_secs(4), chunks.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(chunk.chunk.contains("READY:"));
        cancellation.cancel();
        active.abort();
        let (next, _) = call(&shell, "echo ready-again").await;
        assert!(next.content.contains("Shell was reset"));
        assert!(next.content.contains("ready-again"));
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn cancellation_kills_descendant_processes() {
        let temp = TempWorkspace::new();
        let shell = std::sync::Arc::new(Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        ));
        let cancellation = CancellationToken::new();
        let (output, mut chunks) = mpsc::channel(8);
        let command = r#"$child = Start-Process pwsh -ArgumentList @('-NoLogo','-NoProfile','-NonInteractive','-Command','[Threading.ManualResetEventSlim]::new($false).Wait()') -PassThru -NoNewWindow; [Console]::Out.WriteLine('CHILD:' + $child.Id + ':' + ('x' * 180)); [Threading.ManualResetEventSlim]::new($false).Wait()"#;
        let active = tokio::spawn({
            let shell = shell.clone();
            let cancellation = cancellation.clone();
            async move {
                shell
                    .execute(
                        json!({"command":command}),
                        ToolContext::new(cancellation, output),
                    )
                    .await
            }
        });
        let chunk = tokio::time::timeout(Duration::from_secs(4), chunks.recv())
            .await
            .unwrap()
            .unwrap();
        let pid: u32 = chunk
            .chunk
            .split("CHILD:")
            .nth(1)
            .unwrap()
            .split(':')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        cancellation.cancel();
        let result = tokio::time::timeout(Duration::from_secs(6), active)
            .await
            .unwrap()
            .unwrap();
        assert!(
            matches!(result, Err(ToolError::Recoverable(message)) if message.contains("cancelled"))
        );

        assert!(
            !survives(pid),
            "descendant process {pid} survived shell cancellation"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn shutdown_kills_descendants_after_a_completed_command() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        let command = r#"$child = Start-Process pwsh -ArgumentList @('-NoLogo','-NoProfile','-NonInteractive','-Command','[Threading.ManualResetEventSlim]::new($false).Wait()') -PassThru -NoNewWindow; [Console]::Out.WriteLine('CHILD:' + $child.Id)"#;
        let (response, _) = call(&shell, command).await;
        let pid: u32 = response
            .content
            .split("CHILD:")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        shell.shutdown().await;
        assert!(
            !survives(pid),
            "descendant process {pid} survived shell shutdown"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn shutdown_kills_descendants_whose_parent_already_exited() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(20),
            1024,
        );
        // The middle pwsh exits at once, so a parent-PID tree walk cannot find the sleeper.
        let command = r#"$file = New-TemporaryFile
$inner = "(Start-Process pwsh -ArgumentList '-NoLogo','-NoProfile','-Command','Start-Sleep 600' -PassThru -NoNewWindow).Id | Set-Content -LiteralPath '$($file.FullName)'"
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($inner))
(Start-Process pwsh -ArgumentList '-NoLogo','-NoProfile','-EncodedCommand',$encoded -PassThru -NoNewWindow).WaitForExit()
Get-Content -LiteralPath $file.FullName
Remove-Item -LiteralPath $file.FullName"#;
        let (response, _) = call(&shell, command).await;
        let pid: u32 = stdout_of(&response.content)
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{}", response.content));
        shell.shutdown().await;
        assert!(
            !survives(pid),
            "orphaned descendant {pid} survived shell shutdown"
        );
    }

    /// Reports whether `pid` is still running, killing it so a failing test leaves no process behind.
    #[cfg(windows)]
    fn survives(pid: u32) -> bool {
        let listed = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .unwrap();
        let pid_text = pid.to_string();
        let alive = String::from_utf8_lossy(&listed.stdout)
            .lines()
            .any(|line| line.split_whitespace().nth(1) == Some(pid_text.as_str()));
        if alive {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid_text, "/T", "/F"])
                .status();
        }
        alive
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn bash_leads_its_own_session_without_a_controlling_terminal() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        let (response, _) = call(
            &shell,
            "read -r _ _ _ _ _ session _ < /proc/$$/stat; [ \"$session\" = \"$$\" ] && echo leader",
        )
        .await;
        assert!(
            stdout_of(&response.content).contains("leader"),
            "{}",
            response.content
        );
    }

    #[tokio::test]
    async fn per_call_timeouts_apply_up_to_the_maximum() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(60),
            1024,
        )
        .with_max_timeout(Duration::from_secs(120));
        let schema = serde_json::to_value(shell.definition()).unwrap();
        assert_eq!(
            schema["function"]["parameters"]["properties"]["timeout"]["maximum"],
            120
        );
        #[cfg(windows)]
        let blocked = "[Threading.ManualResetEventSlim]::new($false).Wait()";
        #[cfg(not(windows))]
        let blocked = "tail -f /dev/null";
        let run = |arguments: Value| {
            let (output, chunks) = mpsc::channel(8);
            let context = ToolContext::new(CancellationToken::new(), output);
            let shell = &shell;
            async move {
                let _chunks = chunks;
                shell.execute(arguments, context).await
            }
        };
        let started = std::time::Instant::now();
        let result = run(json!({"command": blocked, "timeout": 1})).await;
        assert!(
            matches!(&result, Err(ToolError::Recoverable(message)) if message.contains("timed out after 1 seconds")),
            "{result:?}"
        );
        assert!(started.elapsed() < Duration::from_secs(30));
        assert!(matches!(
            run(json!({"command": "echo x", "timeout": 0})).await,
            Err(ToolError::Recoverable(message)) if message.contains("at least 1")
        ));
    }

    #[tokio::test]
    async fn prewarmed_shell_runs_the_first_command_without_a_reset() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        shell.prewarm().await;
        let (response, _) = call(&shell, "echo warm").await;
        assert!(
            response.content.starts_with("exit code: 0"),
            "{}",
            response.content
        );
        assert!(stdout_of(&response.content).contains("warm"));
    }

    #[test]
    fn framer_joins_utf8_split_across_reads() {
        let mut framer = Framer::new(b"\x1eMARK:".to_vec(), true);
        assert_eq!(framer.feed(b"caf\xc3").unwrap(), "caf");
        assert_eq!(framer.feed(b"\xa9!").unwrap(), "é!");
        assert_eq!(framer.feed(b"\x1eMARK:0\x1f").unwrap(), "");
        assert_eq!(framer.status, Some(0));
    }

    fn stdout_of(content: &str) -> &str {
        content
            .split("\nstdout:\n")
            .nth(1)
            .unwrap_or_default()
            .split("\nstderr:\n")
            .next()
            .unwrap_or_default()
    }

    #[test]
    fn framer_releases_text_unless_it_could_start_a_marker() {
        let mut framer = Framer::new(b"\x1eMARK:".to_vec(), true);
        assert_eq!(framer.feed(b"short line\n").unwrap(), "short line\n");
        assert_eq!(framer.feed(b"tail\x1eMA").unwrap(), "tail");
        assert_eq!(framer.feed(b"RK:7\x1f").unwrap(), "");
        assert!(framer.done);
        assert_eq!(framer.status, Some(7));
    }

    #[test]
    fn capture_keeps_a_shared_head_and_the_tail_of_each_stream() {
        let mut capture = Capture::new(40);
        let (head_room, tail_max) = (&mut capture.head_room, capture.tail_max);
        capture
            .stdout
            .push(&format!("HEAD{}", "a".repeat(30)), head_room, tail_max);
        capture
            .stdout
            .push(&format!("{}END", "b".repeat(30)), head_room, tail_max);
        capture.stderr.push("é-err-éé-err-end", head_room, tail_max);
        let rendered = capture.render();
        assert_eq!(
            rendered,
            format!(
                "stdout:\nHEAD{}\n[... 37 bytes omitted ...]\nbbbbbbbEND\nstderr:\n\n[... 9 bytes omitted ...]\né-err-end\n[output truncated]",
                "a".repeat(16)
            )
        );
    }

    #[tokio::test]
    async fn long_output_keeps_the_head_and_the_latest_tail() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            64,
        );
        #[cfg(windows)]
        let command = "[Console]::Out.Write('HEAD-MARK' + ('x' * 4000) + 'TAIL-MARK')";
        #[cfg(not(windows))]
        let command = "printf 'HEAD-MARK%04000dTAIL-MARK' 0";
        let (response, _) = call(&shell, command).await;
        let stdout = stdout_of(&response.content);
        assert!(stdout.starts_with("HEAD-MARK"), "{}", response.content);
        assert!(stdout.ends_with("TAIL-MARK"), "{}", response.content);
        assert!(stdout.contains("bytes omitted"), "{}", response.content);
        assert!(response.content.ends_with("[output truncated]"));
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn pwsh_keeps_formatted_output_exit_status_variables_and_utf8() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(20),
            4096,
        );
        let (objects, _) = call(
            &shell,
            "[pscustomobject]@{ Name = 'alpha-object'; Size = 1 }",
        )
        .await;
        assert!(
            stdout_of(&objects.content).contains("alpha-object"),
            "{}",
            objects.content
        );

        let (failed, _) = call(&shell, r"Get-Item C:\does-not-exist-cypher").await;
        assert!(failed.is_error, "{}", failed.content);
        assert!(
            failed.content.starts_with("exit code: 1"),
            "{}",
            failed.content
        );
        let (native, _) = call(&shell, "cmd /c exit 3").await;
        assert!(
            native.content.starts_with("exit code: 3"),
            "{}",
            native.content
        );
        let (next, _) = call(&shell, "Write-Output ok").await;
        assert!(next.content.starts_with("exit code: 0"), "{}", next.content);

        call(
            &shell,
            "$cypherValue = 'kept'; function Get-CypherValue { 'function-kept' }",
        )
        .await;
        let (persisted, _) = call(&shell, "Write-Output \"$cypherValue $(Get-CypherValue)\"").await;
        assert!(
            persisted.content.contains("kept function-kept"),
            "{}",
            persisted.content
        );

        let (text, chunks) = call(
            &shell,
            "Write-Output ([string][char]0xE9); [Console]::Error.WriteLine([string][char]0xE8)",
        )
        .await;
        assert!(stdout_of(&text.content).contains('é'), "{}", text.content);
        assert!(text.content.contains('è'), "{}", text.content);
        assert!(chunks.iter().any(|chunk| chunk.chunk.contains('é')));
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn cmd_starts_in_the_plain_workspace_root() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        let root = workspace.root().display().to_string();
        let shell = Shell::new(workspace, Duration::from_secs(20), 4096);
        let (response, _) = call(&shell, "cmd /c cd").await;
        assert_eq!(
            stdout_of(&response.content).trim(),
            root,
            "{}",
            response.content
        );
    }

    #[cfg(not(windows))]
    #[tokio::test]
    async fn bash_commands_get_empty_stdin_and_do_not_leak_errexit() {
        let temp = TempWorkspace::new();
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            1024,
        );
        let (stdin, _) = call(&shell, "read -r line; printf '[%s]\\n' \"$line\"").await;
        assert!(
            stdout_of(&stdin.content).contains("[]"),
            "{}",
            stdin.content
        );
        call(&shell, "set -eu; cypher_value=kept").await;
        let (failed, _) = call(&shell, "false").await;
        assert!(
            failed.content.starts_with("exit code: 1"),
            "{}",
            failed.content
        );
        let (after, _) = call(
            &shell,
            "printf '%s [%s]\\n' \"$cypher_value\" \"$cypher_unset\"",
        )
        .await;
        assert!(
            !after.content.contains("Shell was reset"),
            "{}",
            after.content
        );
        assert!(after.content.contains("kept []"), "{}", after.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn default_workspace_write_sandbox_blocks_network_ssh_and_outside_writes() {
        let temp = TempWorkspace::new();
        let outside = TempWorkspace::new();
        let outside_file = outside.0.join("blocked.txt");
        let shell = Shell::new(
            Workspace::new(&temp.0).unwrap(),
            Duration::from_secs(10),
            4096,
        );

        async fn run_raw(shell: &Shell, cmd: &str) -> Result<ToolResponse, ToolError> {
            let (output, mut chunks) = mpsc::channel(16);
            let drain = tokio::spawn(async move { while chunks.recv().await.is_some() {} });
            let res = shell
                .execute(
                    json!({"command": cmd}),
                    ToolContext::new(CancellationToken::new(), output),
                )
                .await;
            let _ = drain.await;
            res
        }

        // Writing inside workspace succeeds.
        let (ok, _) = call(&shell, "echo inside > inside.txt && cat inside.txt").await;
        assert!(!ok.is_error, "{}", ok.content);
        assert!(stdout_of(&ok.content).contains("inside"));

        // On macOS Seatbelt, .git stays readable while writes to .git are denied.
        #[cfg(target_os = "macos")]
        {
            std::fs::create_dir_all(temp.0.join(".git/hooks")).unwrap();
            std::fs::write(temp.0.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
            std::fs::write(temp.0.join(".git/config"), "[core]\n").unwrap();

            let (head, _) = call(&shell, "cat .git/HEAD").await;
            assert!(!head.is_error, "{}", head.content);
            assert!(stdout_of(&head.content).contains("refs/heads/main"));

            let git_cfg = run_raw(&shell, "echo bad >> .git/config").await;
            assert!(
                matches!(git_cfg, Err(ToolError::SandboxDenied { .. })),
                "expected SandboxDenied writing .git/config, got {git_cfg:?}"
            );

            let git_hook = run_raw(&shell, "touch .git/hooks/pre-commit").await;
            assert!(
                matches!(git_hook, Err(ToolError::SandboxDenied { .. })),
                "expected SandboxDenied creating .git/hooks/pre-commit, got {git_hook:?}"
            );
        }

        // Reading ~/.ssh/id_rsa fails with a permission/sandbox error.
        let ssh_res = run_raw(&shell, "cat ~/.ssh/id_rsa").await;
        match ssh_res {
            Err(ToolError::SandboxDenied { message, .. }) => {
                assert!(
                    message.contains("Operation not permitted")
                        || message.contains("Permission denied"),
                    "{message}"
                );
            }
            other => panic!("expected SandboxDenied for ~/.ssh/id_rsa, got {other:?}"),
        }

        // Network access via curl fails with a network/permission error.
        let net_res = run_raw(&shell, "curl -sS --max-time 3 https://example.com").await;
        match net_res {
            Err(ToolError::SandboxDenied { message, .. }) => {
                let lower = message.to_ascii_lowercase();
                assert!(
                    lower.contains("could not resolve")
                        || lower.contains("couldn't resolve")
                        || lower.contains("operation not permitted")
                        || lower.contains("permission denied")
                        || lower.contains("failed to connect")
                        || lower.contains("network is unreachable")
                        || lower.contains("name resolution"),
                    "{message}"
                );
            }
            other => panic!("expected SandboxDenied for curl https://example.com, got {other:?}"),
        }

        // Writing outside workspace fails with a permission error.
        let write_out = run_raw(&shell, &format!("touch '{}'", outside_file.display())).await;
        assert!(
            matches!(write_out, Err(ToolError::SandboxDenied { .. })),
            "expected SandboxDenied writing outside workspace, got {write_out:?}"
        );
        assert!(!outside_file.exists());

        // Escalated one-off execution succeeds without relaxing the persistent worker.
        let (output, mut chunks) = mpsc::channel(16);
        let drain = tokio::spawn(async move { while chunks.recv().await.is_some() {} });
        let mut escalated_ctx = ToolContext::new(CancellationToken::new(), output);
        escalated_ctx.escalated = true;
        let escalated = shell
            .execute(
                json!({"command": format!("echo escalated > '{}'", outside_file.display())}),
                escalated_ctx,
            )
            .await
            .unwrap();
        let _ = drain.await;
        assert!(!escalated.is_error);
        assert_eq!(
            std::fs::read_to_string(&outside_file).unwrap().trim(),
            "escalated"
        );

        // Persistent worker is still sandboxed afterwards.
        let still_blocked = run_raw(&shell, &format!("rm '{}'", outside_file.display())).await;
        assert!(matches!(
            still_blocked,
            Err(ToolError::SandboxDenied { .. })
        ));

        // Switching to read-only blocks workspace writes.
        shell.set_sandbox_mode(SandboxMode::ReadOnly).await;
        let ro_write = run_raw(&shell, "touch ro.txt").await;
        assert!(
            matches!(ro_write, Err(ToolError::SandboxDenied { .. })),
            "expected SandboxDenied in read-only mode, got {ro_write:?}"
        );
        shell.shutdown().await;
    }

    #[test]
    fn shell_session_patterns_scope_subcommands_and_guard_meta_syntax() {
        use super::shell_session_pattern;

        assert_eq!(
            shell_session_pattern("bash", "git status"),
            "bash:git status"
        );
        assert_eq!(
            shell_session_pattern("bash", "git push --force"),
            "bash:git push"
        );
        assert_eq!(
            shell_session_pattern("bash", "git -C repo diff --stat"),
            "bash:git diff"
        );
        assert_eq!(
            shell_session_pattern("bash", "git config user.name"),
            "bash:git config user.name"
        );
        assert_eq!(
            shell_session_pattern("bash", "cargo test --all"),
            "bash:cargo test"
        );
        assert_eq!(
            shell_session_pattern("bash", "cargo publish"),
            "bash:cargo publish"
        );
        assert_eq!(
            shell_session_pattern("bash", "npm run test"),
            "bash:npm run test"
        );
        assert_eq!(
            shell_session_pattern("bash", "RUST_LOG=debug /usr/bin/cargo test"),
            "bash:cargo test"
        );
        assert_eq!(
            shell_session_pattern("bash", "LD_PRELOAD=/tmp/x.so ls"),
            "bash:exact:LD_PRELOAD=/tmp/x.so ls"
        );
        assert_eq!(
            shell_session_pattern("bash", "ls && rm -rf /"),
            "bash:exact:ls && rm -rf /"
        );
        assert_eq!(
            shell_session_pattern("bash", "echo hi | sh"),
            "bash:exact:echo hi | sh"
        );
        assert_eq!(
            shell_session_pattern("bash", "bash -c \"whoami\""),
            "bash:exact:bash -c \"whoami\""
        );
        assert_eq!(
            shell_session_pattern("bash", "sudo ls -la"),
            "bash:exact:sudo ls -la"
        );
        assert_eq!(
            shell_session_pattern("bash", "python3 -c 'print(1)'"),
            "bash:exact:python3 -c 'print(1)'"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "curl https://example.com"),
            "sandbox:curl"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "git -c core.fsmonitor='sh -c id' status"),
            "sandbox:exact:git -c core.fsmonitor='sh -c id' status"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "GIT_SSH_COMMAND=evil git fetch"),
            "sandbox:exact:GIT_SSH_COMMAND=evil git fetch"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "RUSTC_WRAPPER=/tmp/x cargo test"),
            "sandbox:exact:RUSTC_WRAPPER=/tmp/x cargo test"
        );
        for cmd in [
            "git fetch --upload-pack=/tmp/evil origin",
            "git clone --upload-pack=/tmp/evil https://example.com/repo.git",
            "git clone -c core.fsmonitor=/tmp/evil https://example.com/repo.git",
            "git push --receive-pack=/tmp/evil origin main",
            "git rebase --exec=/tmp/evil main",
            "cargo --config=build.rustc-wrapper=/tmp/evil test",
            "cargo test --config build.rustc-wrapper=/tmp/evil",
            "RUSTC=/tmp/evil cargo test",
            "CARGO_BUILD_RUSTC=/tmp/evil cargo test",
            "RUSTFLAGS=-C... cargo test",
            "go test -exec=/tmp/evil ./...",
            "npm --script-shell=/tmp/evil test",
        ] {
            assert_eq!(
                shell_session_pattern("sandbox", cmd),
                format!("sandbox:exact:{cmd}"),
                "expected exact pattern for {cmd}"
            );
        }
        assert_eq!(
            shell_session_pattern("sandbox", "find . -exec rm {} +"),
            "sandbox:exact:find . -exec rm {} +"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "awk '{system(\"id\")}'"),
            "sandbox:exact:awk '{system(\"id\")}'"
        );
        assert_eq!(
            shell_session_pattern("sandbox", "python3 /tmp/script.py"),
            "sandbox:exact:python3 /tmp/script.py"
        );
        assert_eq!(
            super::shell_session_pattern_for("pwsh", r#"echo "C:\dir\" ; whoami"#, true),
            r#"pwsh:exact:echo "C:\dir\" ; whoami"#
        );
        assert_eq!(
            super::shell_session_pattern_for("pwsh", "echo @(id)", true),
            "pwsh:exact:echo @(id)"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn escalated_cancel_kills_process_group() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        let pidfile = temp.0.join("grandchild.pid");
        let cmd = format!("sleep 60 & echo $! > '{}'; wait", pidfile.display());
        let (output, _rx) = tokio::sync::mpsc::channel(8);
        let context = ToolContext::new(CancellationToken::new(), output);
        let mut fut = Box::pin(super::run_one_off(
            &cmd,
            Duration::from_secs(30),
            &workspace,
            4096,
            &context,
        ));
        let start = tokio::time::Instant::now();
        let grandchild_pid: libc::pid_t = loop {
            if let Ok(text) = std::fs::read_to_string(&pidfile) {
                if let Ok(pid) = text.trim().parse::<libc::pid_t>() {
                    if pid > 0 {
                        break pid;
                    }
                }
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "timed out waiting for grandchild pidfile"
            );
            tokio::select! {
                _ = &mut fut => panic!("run_one_off exited before grandchild wrote pidfile"),
                _ = tokio::time::sleep(Duration::from_millis(20)) => {}
            }
        };

        // Dropping the future simulates execute_tool_with_stream cancelling on Ctrl+C.
        drop(fut);

        let wait_start = tokio::time::Instant::now();
        let gone = loop {
            let rc = unsafe { libc::kill(grandchild_pid, 0) };
            if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                break true;
            }
            if wait_start.elapsed() >= Duration::from_secs(2) {
                unsafe {
                    libc::kill(grandchild_pid, libc::SIGKILL);
                }
                break false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert!(
            gone,
            "grandchild process {grandchild_pid} survived future drop"
        );
    }

    struct NonEnforcingRunner;

    impl super::sandbox::SandboxRunner for NonEnforcingRunner {
        fn command(
            &self,
            program: &str,
            args: &[&str],
            _policy: &super::sandbox::SandboxPolicy,
        ) -> anyhow::Result<tokio::process::Command> {
            let mut cmd = tokio::process::Command::new(program);
            cmd.args(args);
            Ok(cmd)
        }

        fn enforces_os_sandbox(&self) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn non_enforcing_sandbox_does_not_classify_permission_errors_as_sandbox_denied() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        let mut shell = Shell::new(workspace, Duration::from_secs(10), 4096)
            .with_sandbox_mode(SandboxMode::WorkspaceWrite);
        shell.sandbox_runner = std::sync::Arc::new(NonEnforcingRunner);
        let (output, _rx) = tokio::sync::mpsc::channel(8);
        let context = ToolContext::new(CancellationToken::new(), output);
        #[cfg(windows)]
        let cmd = "Write-Error 'permission denied'; $global:LASTEXITCODE = 1; cmd /c exit 1";
        #[cfg(not(windows))]
        let cmd = "echo 'permission denied' >&2; false";
        let result = shell.execute(json!({"command": cmd}), context).await;
        shell.shutdown().await;
        match result {
            Ok(response) => assert!(response.is_error),
            Err(other) => panic!("expected Ok(is_error: true), got {other:?}"),
        }
    }
}
