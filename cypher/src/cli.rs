use std::borrow::Cow;
use std::env;
use std::ffi::OsString;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::agent::events::{describe_call, AgentEvent};
use crate::agent::runtime::{Agent, ApprovalDecision, ApprovalPrompt, Approver, TurnOutcome};
use crate::agent::session::{default_sessions_dir, list_sessions, resolve_session_path, Session};
use crate::config::{AgentMode, Config, Overrides, SandboxMode, ThemeName, WorkspaceConfig};
use crate::llm::chat_completions::ChatCompletionsProvider;
use crate::tools::editor::Editor;
use crate::tools::search::{GlobTool, GrepTool};
use crate::tools::shell::Shell;
use crate::tools::{OutputStream, ToolRegistry};
use crate::workspace::Workspace;

const HELP: &str = "Cypher local LLM harness. Supports agent/coding mode and chat/writing mode.

Usage: cypher [OPTIONS] [TASK]

Without a task, opens the terminal UI. A task runs headlessly.

Options:
  --config <PATH>             Configuration file
  --base-url <URL>            Chat Completions base URL
  --model <MODEL>             Model name
  --context-window <TOKENS>   Context window token budget for compaction
  --mode <MODE>               Harness mode: agent (default) or chat
  --preset <NAME>             System prompt / mode preset from config or built-ins
  --root <PATH>               Workspace root
  --system-prompt <TEXT>      System prompt
  --max-iterations <COUNT>    Maximum LLM requests
  --command-timeout <SECONDS> Command timeout
  --sandbox <MODE>            Sandbox mode: read-only, workspace-write, off
  --theme <NAME>              Color theme: default, dark, light, high-contrast
  --resume [PATH|NAME]        Resume a saved session (defaults to latest)
  --list-sessions             List saved sessions and exit
  --confirm                   Ask before each shell command
  -h, --help                  Show this help
";

#[derive(Default)]
pub struct Args {
    config: Option<PathBuf>,
    base_url: Option<String>,
    model: Option<String>,
    context_window: Option<usize>,
    mode: Option<AgentMode>,
    preset: Option<String>,
    root: Option<PathBuf>,
    system_prompt: Option<String>,
    max_iterations: Option<usize>,
    command_timeout: Option<u64>,
    sandbox: Option<SandboxMode>,
    theme: Option<ThemeName>,
    resume: Option<Option<String>>,
    list_sessions: bool,
    confirm: bool,
    task: Option<String>,
}

impl Args {
    fn parse_from(args: impl IntoIterator<Item = OsString>) -> Result<Option<Self>> {
        let mut args = args.into_iter().peekable();
        let _program = args.next();
        let mut parsed = Self::default();
        let mut has_task = false;
        let mut positional_only = false;

        while let Some(argument) = args.next() {
            if !positional_only && (argument == "--help" || argument == "-h") {
                return Ok(None);
            }
            if !positional_only && argument == "--" {
                positional_only = true;
                continue;
            }
            if !positional_only && argument == "--confirm" {
                parsed.confirm = true;
                continue;
            }
            if !positional_only && argument == "--list-sessions" {
                parsed.list_sessions = true;
                continue;
            }
            let text = argument
                .to_str()
                .ok_or_else(|| anyhow!("task or option is not UTF-8"))?;
            if !positional_only && text.starts_with('-') {
                let (flag, inline_value) =
                    text.split_once('=').map_or((text, None), |(flag, value)| {
                        (flag, Some(OsString::from(value)))
                    });
                if flag == "--confirm" || flag == "--list-sessions" {
                    bail!("{flag} takes no value");
                }
                if flag == "--resume" {
                    let target = if let Some(val) = inline_value {
                        let s = val
                            .into_string()
                            .map_err(|_| anyhow!("--resume requires UTF-8"))?;
                        (!s.trim().is_empty()).then_some(s)
                    } else if let Some(next) = args.peek() {
                        let next_str = next.to_str().unwrap_or_default();
                        if !next_str.starts_with('-') {
                            let val = args.next().unwrap();
                            let s = val
                                .into_string()
                                .map_err(|_| anyhow!("--resume requires UTF-8"))?;
                            (!s.trim().is_empty()).then_some(s)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    parsed.resume = Some(target);
                    continue;
                }
                if !matches!(
                    flag,
                    "--config"
                        | "--base-url"
                        | "--model"
                        | "--context-window"
                        | "--mode"
                        | "--preset"
                        | "--root"
                        | "--system-prompt"
                        | "--max-iterations"
                        | "--command-timeout"
                        | "--sandbox"
                        | "--theme"
                ) {
                    bail!("unknown option: {flag}");
                }
                let value = inline_value
                    .or_else(|| args.next())
                    .ok_or_else(|| anyhow!("{flag} requires a value"))?;
                match flag {
                    "--config" => parsed.config = Some(value.into()),
                    "--root" => parsed.root = Some(value.into()),
                    "--base-url" => {
                        parsed.base_url = Some(
                            value
                                .into_string()
                                .map_err(|_| anyhow!("{flag} requires UTF-8"))?,
                        )
                    }
                    "--model" => {
                        parsed.model = Some(
                            value
                                .into_string()
                                .map_err(|_| anyhow!("{flag} requires UTF-8"))?,
                        )
                    }
                    "--mode" => {
                        let raw = value
                            .into_string()
                            .map_err(|_| anyhow!("{flag} requires UTF-8"))?;
                        parsed.mode = Some(AgentMode::parse(&raw)?);
                    }
                    "--preset" => {
                        parsed.preset = Some(
                            value
                                .into_string()
                                .map_err(|_| anyhow!("{flag} requires UTF-8"))?,
                        )
                    }
                    "--context-window" => {
                        parsed.context_window = Some(
                            value
                                .to_string_lossy()
                                .parse()
                                .map_err(|_| anyhow!("{flag} requires a positive integer"))?,
                        )
                    }
                    "--system-prompt" => {
                        parsed.system_prompt = Some(
                            value
                                .into_string()
                                .map_err(|_| anyhow!("{flag} requires UTF-8"))?,
                        )
                    }
                    "--max-iterations" => {
                        parsed.max_iterations = Some(
                            value
                                .to_string_lossy()
                                .parse()
                                .map_err(|_| anyhow!("{flag} requires a positive integer"))?,
                        )
                    }
                    "--command-timeout" => {
                        parsed.command_timeout = Some(
                            value
                                .to_string_lossy()
                                .parse()
                                .map_err(|_| anyhow!("{flag} requires a positive integer"))?,
                        )
                    }
                    "--sandbox" => {
                        let raw = value
                            .into_string()
                            .map_err(|_| anyhow!("{flag} requires UTF-8"))?;
                        parsed.sandbox = Some(SandboxMode::parse(&raw)?);
                    }
                    "--theme" => {
                        let raw = value
                            .into_string()
                            .map_err(|_| anyhow!("{flag} requires UTF-8"))?;
                        parsed.theme = Some(ThemeName::parse(&raw)?);
                    }
                    _ => unreachable!(),
                }
            } else if has_task {
                bail!("expected exactly one task");
            } else {
                parsed.task = Some(text.to_owned());
                has_task = true;
            }
        }
        Ok(Some(parsed))
    }
}

pub async fn run() -> ExitCode {
    let args = match Args::parse_from(env::args_os()) {
        Ok(Some(args)) => args,
        Ok(None) => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("cypher: {error}");
            return ExitCode::from(2);
        }
    };
    match run_with(args).await {
        Ok(status) => ExitCode::from(status),
        Err(error) => {
            eprintln!("cypher: {}", terminal_text(&format!("{error:#}")));
            ExitCode::FAILURE
        }
    }
}

async fn run_with(args: Args) -> Result<u8> {
    if args.list_sessions {
        let dir =
            default_sessions_dir().ok_or_else(|| anyhow!("cannot determine sessions directory"))?;
        let sessions = list_sessions(&dir)?;
        if sessions.is_empty() {
            println!("No saved sessions in {}", dir.display());
        } else {
            for s in sessions {
                let model = s.model.as_deref().unwrap_or("-");
                let mode = s.mode.map_or("agent", AgentMode::as_str);
                let preview = if s.preview.is_empty() {
                    "(empty)"
                } else {
                    s.preview.as_str()
                };
                let label = if s.is_latest {
                    format!("{} (unsaved)", s.id)
                } else {
                    s.id.clone()
                };
                println!(
                    "{}  {} msgs  [{}/{}]  {}  ({})",
                    label,
                    s.message_count,
                    mode,
                    model,
                    terminal_text(preview),
                    s.path.display()
                );
            }
        }
        return Ok(0);
    }

    let explicit_mode = args.mode;
    let explicit_preset = args.preset.clone();
    let explicit_system_prompt = args.system_prompt.clone();
    let task = args.task;
    let config = Config::load(
        args.config.as_deref(),
        Overrides {
            base_url: args.base_url,
            model: args.model,
            context_window: args.context_window,
            root: args.root,
            mode: args.mode,
            preset: args.preset,
            system_prompt: args.system_prompt,
            max_iterations: args.max_iterations,
            command_timeout: args.command_timeout,
            confirm_commands: args.confirm,
            sandbox_mode: args.sandbox,
            theme: args.theme,
        },
    )?;
    let confirm = config.agent.confirm_commands;
    if confirm && task.is_some() && !io::stdin().is_terminal() {
        bail!("--confirm needs an interactive terminal to ask on");
    }

    let model = config.llm.model.clone();
    let provider = Arc::new(ChatCompletionsProvider::new(
        &config.llm.base_url,
        config.llm.api_key.clone(),
        Duration::from_secs(config.llm.idle_timeout),
    )?);
    let mut agent = Agent::new(provider, model.clone(), config.agent.max_iterations)
        .with_context_window(config.llm.context_window);
    if let Some(budget) = config.agent.max_history_bytes {
        agent = agent.with_history_budget(budget);
    }

    let sessions_dir = default_sessions_dir();
    let mut session = if let Some(target) = args.resume {
        let dir = sessions_dir
            .as_ref()
            .ok_or_else(|| anyhow!("cannot determine sessions directory"))?;
        let path = resolve_session_path(dir, target.as_deref())?;
        let mut loaded = Session::load(
            &path,
            ToolRegistry::default(),
            Some(&config.agent.system_prompt),
        )?;
        apply_resume_overrides(
            &mut loaded,
            &config,
            explicit_mode,
            explicit_preset.as_deref(),
            explicit_system_prompt.as_deref(),
        );
        loaded
    } else {
        let session = Session::new(config.agent.system_prompt, ToolRegistry::default())
            .with_mode(config.agent.mode);
        if let Some(dir) = sessions_dir.clone() {
            session.with_persistence(
                dir,
                Some(config.workspace.root.clone()),
                Some(model.clone()),
            )
        } else {
            session.with_persistence_unavailable("cannot determine sessions directory")
        }
    };

    let mut shell: Option<Arc<Shell>> = None;
    if session.mode() == AgentMode::Agent {
        let (tools, sh) = registered_tools(&config.workspace)?;
        session.tools = tools;
        session.set_extra_system_context(Some(crate::context::build_agent_context(
            &config.workspace.root,
            config.workspace.sandbox_mode,
        )));
        shell = Some(sh);
    }

    let interactive = io::stdin().is_terminal() && io::stdout().is_terminal();
    if let Some(sh) = shell.as_ref() {
        if task.is_some() || interactive {
            sh.prewarm().await;
        }
    }
    let result = if let Some(task) = task {
        let agent = if io::stdin().is_terminal() {
            agent
                .with_approver(Arc::new(TerminalApprover))
                .with_precall_confirmation(confirm)
        } else {
            agent
        };
        let cancellation = CancellationToken::new();
        let interrupt = tokio::spawn({
            let cancellation = cancellation.clone();
            async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancellation.cancel();
                }
            }
        });
        // Unlocked handles, so an approval prompt can write while events render.
        let result = run_headless(
            &agent,
            &mut session,
            task,
            cancellation,
            &mut io::stdout(),
            &mut io::stderr(),
        )
        .await;
        interrupt.abort();
        result
    } else if interactive {
        let tui_opts = crate::tui::RunOptions {
            model,
            workspace: config.workspace,
            theme: config.ui.theme,
            presets: config.presets,
            sessions_dir,
            confirm,
            shell,
        };
        let final_shell = crate::tui::run(agent, session, tui_opts).await?;
        shell = final_shell;
        Ok(0)
    } else {
        Err(anyhow!(
            "interactive terminal required; pass a task for headless mode"
        ))
    };
    if let Some(sh) = shell {
        sh.shutdown().await;
    }
    result
}

pub(crate) fn new_shell(workspace_cfg: &WorkspaceConfig) -> Result<Arc<Shell>> {
    let workspace = Workspace::new(&workspace_cfg.root)?;
    Ok(Arc::new(
        Shell::new(
            workspace,
            Duration::from_secs(workspace_cfg.command_timeout),
            workspace_cfg.max_tool_output_bytes,
        )
        .with_max_timeout(Duration::from_secs(workspace_cfg.max_command_timeout))
        .with_sandbox_mode(workspace_cfg.sandbox_mode),
    ))
}

pub(crate) fn build_tool_registry(
    workspace_cfg: &WorkspaceConfig,
    shell: Arc<Shell>,
) -> Result<ToolRegistry> {
    let workspace = Workspace::new(&workspace_cfg.root)?;
    let mut tools = ToolRegistry::default();
    let sandbox_mode = shell.sandbox_mode_handle();
    tools.register(shell)?;
    tools.register(Arc::new(
        Editor::new(workspace.clone(), workspace_cfg.max_tool_output_bytes)
            .with_sandbox_mode(sandbox_mode),
    ))?;
    tools.register(Arc::new(GlobTool::new(
        workspace.clone(),
        workspace_cfg.max_tool_output_bytes,
    )))?;
    tools.register(Arc::new(GrepTool::new(
        workspace,
        workspace_cfg.max_tool_output_bytes,
    )))?;
    Ok(tools)
}

pub(crate) fn registered_tools(
    workspace_cfg: &WorkspaceConfig,
) -> Result<(ToolRegistry, Arc<Shell>)> {
    let shell = new_shell(workspace_cfg)?;
    let tools = build_tool_registry(workspace_cfg, shell.clone())?;
    Ok((tools, shell))
}

/// Asks on the terminal before each call or escalation that requires approval.
struct TerminalApprover;

#[async_trait]
impl Approver for TerminalApprover {
    async fn approve(&self, prompt: &ApprovalPrompt) -> ApprovalDecision {
        let mut msg = format!("\nAllow {}?", terminal_text(&prompt.summary));
        if let Some(detail) = prompt.detail.as_deref().filter(|d| !d.is_empty()) {
            msg.push('\n');
            msg.push_str(&terminal_text(detail));
        }
        msg.push_str(&format!(
            "\n[y] Allow once  [a] Allow for session ({})  [n] Deny: ",
            terminal_text(&prompt.session_pattern)
        ));
        let (answer, reply) = oneshot::channel();
        // A detached thread, unlike spawn_blocking, cannot delay exit after a cancelled turn.
        std::thread::spawn(move || {
            let mut stderr = io::stderr();
            let _ = stderr
                .write_all(msg.as_bytes())
                .and_then(|()| stderr.flush());
            let mut line = String::new();
            let decision = if io::stdin().read_line(&mut line).is_ok() {
                match line.trim().to_ascii_lowercase().as_str() {
                    "y" | "yes" => ApprovalDecision::AllowOnce,
                    "a" | "always" => ApprovalDecision::AllowForSession,
                    _ => ApprovalDecision::Deny,
                }
            } else {
                ApprovalDecision::Deny
            };
            let _ = answer.send(decision);
        });
        reply.await.unwrap_or(ApprovalDecision::Deny)
    }
}

fn apply_resume_overrides(
    session: &mut Session,
    config: &Config,
    explicit_mode: Option<AgentMode>,
    explicit_preset: Option<&str>,
    explicit_system_prompt: Option<&str>,
) {
    if let Some(preset_name) = explicit_preset {
        if let Some(preset) = config.resolve_preset(preset_name) {
            if let Some(preset_mode) = preset.mode {
                session.set_mode(preset_mode);
            }
            session.set_system_prompt(preset.system_prompt.clone());
        }
    }
    if let Some(mode) = explicit_mode {
        session.set_mode(mode);
        if explicit_preset.is_none() && explicit_system_prompt.is_none() {
            session.sync_default_system_prompt(mode);
        }
    }
    if let Some(prompt) = explicit_system_prompt {
        session.set_system_prompt(prompt.to_owned());
    }
}

async fn run_headless(
    agent: &Agent,
    session: &mut Session,
    task: String,
    cancellation: CancellationToken,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<u8> {
    let (sender, receiver) = mpsc::channel(64);
    let (outcome, rendered) = tokio::join!(
        agent.run_turn(session, task, sender, cancellation),
        render_events(receiver, stdout, stderr),
    );
    rendered?;
    match outcome {
        Ok(TurnOutcome::Completed) => Ok(0),
        Ok(TurnOutcome::Cancelled) => Ok(130),
        Err(error) => Err(anyhow!(error.to_string())),
    }
}

async fn render_events(
    mut events: mpsc::Receiver<AgentEvent>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> Result<()> {
    let mut assistant_line = false;
    // Some(mid_line) while a thinking block is open on stderr.
    let mut thinking: Option<bool> = None;
    let mut terminal_events = 0;
    let mut output = LineBuffer::default();
    while let Some(event) = events.recv().await {
        if !matches!(event, AgentEvent::ReasoningDelta(_)) && thinking.take() == Some(true) {
            writeln!(stderr)?;
        }
        match event {
            AgentEvent::ReasoningDelta(text) => {
                let text = terminal_text(&text);
                if thinking.is_none() {
                    if assistant_line {
                        writeln!(stdout)?;
                        stdout.flush()?;
                        assistant_line = false;
                    }
                    write!(stderr, "[thinking] ")?;
                }
                write!(stderr, "{text}")?;
                stderr.flush()?;
                thinking = Some(!text.ends_with('\n'));
            }
            AgentEvent::AssistantDelta(text) => {
                let text = terminal_text(&text);
                write!(stdout, "{text}")?;
                stdout.flush()?;
                if !text.is_empty() {
                    assistant_line = !text.ends_with('\n');
                }
            }
            AgentEvent::ToolStarted(call) => {
                if assistant_line {
                    writeln!(stdout)?;
                    stdout.flush()?;
                    assistant_line = false;
                }
                writeln!(
                    stderr,
                    "[tool {}] {}",
                    call.id,
                    terminal_text(&describe_call(&call))
                )?;
                stderr.flush()?;
            }
            AgentEvent::ToolOutput {
                call_id,
                stream,
                chunk,
            } => {
                output.write(stderr, &call_id, &stream, &terminal_text(&chunk))?;
                stderr.flush()?;
            }
            AgentEvent::ToolFinished(result) => {
                let streamed = output.finish(stderr)?;
                let status = if result.is_error { "error" } else { "result" };
                // Streamed output is already on screen; repeat only the status line.
                let content = if streamed {
                    result.content.lines().next().unwrap_or_default()
                } else {
                    result.content.as_str()
                };
                writeln!(
                    stderr,
                    "[tool {} {status}] {}",
                    result.call_id,
                    terminal_text(content)
                )?;
                stderr.flush()?;
            }
            AgentEvent::Status(text) => {
                writeln!(stderr, "[status] {}", terminal_text(&text))?;
                stderr.flush()?;
            }
            AgentEvent::Warning(text) => {
                if assistant_line {
                    writeln!(stdout)?;
                    stdout.flush()?;
                    assistant_line = false;
                }
                writeln!(stderr, "[warning] {}", terminal_text(&text))?;
                stderr.flush()?;
            }
            AgentEvent::Error(_) | AgentEvent::Cancelled | AgentEvent::Completed => {
                output.finish(stderr)?;
                terminal_events += 1;
            }
        }
    }
    if assistant_line {
        writeln!(stdout)?;
    }
    if terminal_events != 1 {
        bail!("expected one terminal event, received {terminal_events}");
    }
    Ok(())
}

/// Holds partial output lines so every printed line carries exactly one label.
#[derive(Default)]
struct LineBuffer {
    call_id: String,
    partial: [String; 2],
    streamed: bool,
}

impl LineBuffer {
    fn write(
        &mut self,
        out: &mut impl Write,
        call_id: &str,
        stream: &OutputStream,
        text: &str,
    ) -> io::Result<()> {
        self.streamed = true;
        call_id.clone_into(&mut self.call_id);
        let (label, partial) = match stream {
            OutputStream::Stdout => ("stdout", &mut self.partial[0]),
            OutputStream::Stderr => ("stderr", &mut self.partial[1]),
        };
        partial.push_str(text);
        if let Some(last) = partial.rfind('\n') {
            for line in partial[..last].split('\n') {
                writeln!(out, "[{call_id} {label}] {line}")?;
            }
            partial.drain(..=last);
        }
        Ok(())
    }

    /// Prints any unterminated lines and reports whether the call streamed output.
    fn finish(&mut self, out: &mut impl Write) -> io::Result<bool> {
        for (label, partial) in ["stdout", "stderr"].into_iter().zip(&mut self.partial) {
            if !partial.is_empty() {
                writeln!(out, "[{} {label}] {partial}", self.call_id)?;
                partial.clear();
            }
        }
        Ok(std::mem::take(&mut self.streamed))
    }
}

/// Neutralizes control characters so model or tool output cannot drive the terminal.
fn terminal_text(text: &str) -> Cow<'_, str> {
    let unsafe_char = |character: char| character.is_control() && !matches!(character, '\n' | '\t');
    if !text.chars().any(unsafe_char) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.chars()
            .filter(|character| *character != '\r')
            .map(|character| {
                if unsafe_char(character) {
                    ' '
                } else {
                    character
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;

    use async_trait::async_trait;
    use serde_json::{json, Value};
    use tokio_util::sync::CancellationToken;

    use super::{registered_tools, render_events, run_headless, Args};
    use crate::agent::events::AgentEvent;
    use crate::agent::runtime::Agent;
    use crate::agent::session::Session;
    use crate::config::{Config, SandboxMode};
    use crate::llm::{CompletionDelta, FinishReason, Message, ToolCall};
    use crate::test_support::{response, ScriptedProvider, TempWorkspace};
    use crate::tools::{
        OutputStream, Tool, ToolContext, ToolDefinition, ToolError, ToolRegistry, ToolResponse,
        ToolResult,
    };

    struct MockTool;

    #[async_trait]
    impl Tool for MockTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new("mock", "Inspect a file", json!({"type": "object"}))
        }

        async fn execute(
            &self,
            arguments: Value,
            context: ToolContext,
        ) -> Result<ToolResponse, ToolError> {
            assert_eq!(arguments, json!({"path": "file"}));
            context
                .emit(OutputStream::Stdout, "reading\n")
                .await
                .map_err(ToolError::Fatal)?;
            context
                .emit(OutputStream::Stderr, "note\n")
                .await
                .map_err(ToolError::Fatal)?;
            Ok(ToolResponse::success("file inspected"))
        }
    }

    #[test]
    fn accepts_a_task_and_non_secret_overrides() {
        let args = Args::parse_from(
            [
                "cypher",
                "--model",
                "local",
                "--context-window",
                "262144",
                "--max-iterations",
                "3",
                "inspect code",
            ]
            .into_iter()
            .map(Into::into),
        )
        .unwrap();
        let args = args.unwrap();
        assert_eq!(args.model.as_deref(), Some("local"));
        assert_eq!(args.context_window, Some(262_144));
        assert_eq!(args.max_iterations, Some(3));
        assert_eq!(args.task.as_deref(), Some("inspect code"));
        let themed = Args::parse_from(
            ["cypher", "--theme", "dark", "--theme=light"]
                .into_iter()
                .map(Into::into),
        )
        .unwrap()
        .unwrap();
        assert_eq!(themed.theme, Some(super::ThemeName::Light));
        assert!(
            Args::parse_from(["cypher", "--theme", "invalid"].into_iter().map(Into::into)).is_err()
        );
        assert!(Args::parse_from(["cypher"].into_iter().map(Into::into))
            .unwrap()
            .unwrap()
            .task
            .is_none());
        assert!(
            Args::parse_from(["cypher", "--help"].into_iter().map(Into::into))
                .unwrap()
                .is_none()
        );
        assert!(Args::parse_from(
            ["cypher", "--max-iterations", "wrong", "task"]
                .into_iter()
                .map(Into::into)
        )
        .is_err());
    }

    #[test]
    fn handles_inline_options_and_positional_arguments() {
        let args = Args::parse_from(
            ["cypher", "--root=.", "--", "--task"]
                .into_iter()
                .map(Into::into),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.root, Some(".".into()));
        assert_eq!(args.task.as_deref(), Some("--task"));
        assert!(Args::parse_from(["cypher", "--model"].into_iter().map(Into::into)).is_err());
        assert!(
            Args::parse_from(["cypher", "--unknown", "task"].into_iter().map(Into::into)).is_err()
        );
        assert!(
            Args::parse_from(["cypher", "first", "second"].into_iter().map(Into::into)).is_err()
        );
        let args = Args::parse_from(["cypher", "--confirm", "task"].into_iter().map(Into::into))
            .unwrap()
            .unwrap();
        assert!(args.confirm);
        assert_eq!(args.task.as_deref(), Some("task"));
        assert!(Args::parse_from(["cypher", "--confirm=no"].into_iter().map(Into::into)).is_err());

        let args = Args::parse_from(
            ["cypher", "--sandbox", "read-only", "--resume"]
                .into_iter()
                .map(Into::into),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.sandbox, Some(SandboxMode::ReadOnly));
        assert_eq!(args.resume, Some(None));

        let args = Args::parse_from(
            ["cypher", "--resume=abc", "continue task"]
                .into_iter()
                .map(Into::into),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.resume, Some(Some("abc".into())));
        assert_eq!(args.task.as_deref(), Some("continue task"));

        let args = Args::parse_from(["cypher", "--list-sessions"].into_iter().map(Into::into))
            .unwrap()
            .unwrap();
        assert!(args.list_sessions);

        let args = Args::parse_from(
            ["cypher", "--mode", "chat", "--preset=writing"]
                .into_iter()
                .map(Into::into),
        )
        .unwrap()
        .unwrap();
        assert_eq!(args.mode, Some(crate::config::AgentMode::Chat));
        assert_eq!(args.preset.as_deref(), Some("writing"));
    }

    #[tokio::test]
    async fn renders_labeled_lines_commands_and_neutralized_control_characters() {
        let (sender, receiver) = tokio::sync::mpsc::channel(16);
        let output = |chunk: &str| AgentEvent::ToolOutput {
            call_id: "c1".into(),
            stream: OutputStream::Stdout,
            chunk: chunk.into(),
        };
        for event in [
            AgentEvent::AssistantDelta("\x1b[31mred\x1b[0m".into()),
            AgentEvent::ToolStarted(ToolCall::new(
                "c1".into(),
                "pwsh".into(),
                r#"{"command":"cargo test"}"#.into(),
            )),
            output("par"),
            output("tial\r\nnext"),
            AgentEvent::ToolFinished(ToolResult {
                call_id: "c1".into(),
                content: "exit code: 0\nstdout:\npartial\nnext\nstderr:\n".into(),
                is_error: false,
                diff: None,
            }),
            AgentEvent::Completed,
        ] {
            sender.send(event).await.unwrap();
        }
        drop(sender);
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        render_events(receiver, &mut stdout, &mut stderr)
            .await
            .unwrap();
        assert_eq!(String::from_utf8(stdout).unwrap(), " [31mred [0m\n");
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "[tool c1] pwsh: cargo test\n[c1 stdout] partial\n[c1 stdout] next\n[tool c1 result] exit code: 0\n"
        );
    }

    #[tokio::test]
    async fn renders_reasoning_as_a_labeled_block_on_stderr() {
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            AgentEvent::ReasoningDelta("think\nmore".into()),
            AgentEvent::ReasoningDelta(" still".into()),
            AgentEvent::AssistantDelta("answer".into()),
            AgentEvent::Completed,
        ] {
            sender.send(event).await.unwrap();
        }
        drop(sender);
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        render_events(receiver, &mut stdout, &mut stderr)
            .await
            .unwrap();
        assert_eq!(String::from_utf8(stdout).unwrap(), "answer\n");
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "[thinking] think\nmore still\n"
        );
    }

    #[tokio::test]
    async fn streams_mock_tool_and_final_answer_with_history() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                CompletionDelta::AssistantText("Checking.".into()),
                CompletionDelta::ToolCall {
                    index: 0,
                    id: Some("call-1".into()),
                    name: Some("mock".into()),
                    arguments: Some("{\"path\":\"file\"}".into()),
                },
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("Done.".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Agent::new(provider.clone(), "local", 3);
        let mut tools = ToolRegistry::default();
        tools.register(Arc::new(MockTool)).unwrap();
        let mut session = Session::new("Assist", tools);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let status = run_headless(
            &agent,
            &mut session,
            "inspect code".into(),
            CancellationToken::new(),
            &mut stdout,
            &mut stderr,
        )
        .await
        .unwrap();

        assert_eq!(status, 0);
        assert_eq!(String::from_utf8(stdout).unwrap(), "Checking.\nDone.\n");
        let activity = String::from_utf8(stderr).unwrap();
        assert!(activity.contains("[tool call-1] mock"));
        assert!(activity.contains("[call-1 stdout] reading"));
        assert!(activity.contains("[call-1 stderr] note"));
        assert!(activity.contains("[tool call-1 result] file inspected"));
        assert_eq!(session.history.len(), 5);
        assert_eq!(
            session.history[3],
            Message::Tool {
                tool_call_id: "call-1".into(),
                content: "file inspected".into()
            }
        );
        assert_eq!(
            session.history[4],
            Message::Assistant {
                content: Some("Done.".into()),
                reasoning_content: None,
                tool_calls: vec![]
            }
        );
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].tools.len(), 1);
        assert_eq!(requests[1].messages[3], session.history[3]);
    }

    #[tokio::test]
    async fn cancellation_and_provider_failure_use_distinct_statuses() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![])]));
        let agent = Agent::new(provider, "local", 2);
        let mut session = Session::new("", ToolRegistry::default());
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let status = run_headless(
            &agent,
            &mut session,
            "task".into(),
            cancellation,
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .await
        .unwrap();
        assert_eq!(status, 130);
        assert!(session.history.is_empty());

        let error = run_headless(
            &agent,
            &mut session,
            "task".into(),
            CancellationToken::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("finish event"));
    }

    #[tokio::test]
    async fn scripted_inspect_edit_test_turn_uses_real_tools() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("sample.txt"), "FAIL\n").unwrap();
        let mut config = Config::default();
        config.workspace.root = temp.0.clone();
        let (tools, shell) = registered_tools(&config.workspace).unwrap();
        assert_eq!(tools.definitions().len(), 4);
        #[cfg(windows)]
        let (shell_name, inspect, check) = ("pwsh", "Get-Content sample.txt", "if ((Get-Content sample.txt -Raw).Trim() -eq 'PASS') { Write-Output 'passed' } else { throw 'failed' }");
        #[cfg(not(windows))]
        let (shell_name, inspect, check) = (
            "bash",
            "cat sample.txt",
            "test \"$(cat sample.txt)\" = 'PASS' && echo passed",
        );
        let names: Vec<_> = tools
            .definitions()
            .iter()
            .map(|definition| definition.name().to_owned())
            .collect();
        let mut expected = vec![shell_name, "glob", "grep", "str_replace_editor"];
        expected.sort();
        assert_eq!(names, expected);

        let tool_step = |id: &str, name: &str, args: Value| {
            response(vec![
                CompletionDelta::ToolCall {
                    index: 0,
                    id: Some(id.into()),
                    name: Some(name.into()),
                    arguments: Some(args.to_string()),
                },
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ])
        };
        let provider = Arc::new(ScriptedProvider::new(vec![
            tool_step("call-inspect", shell_name, json!({"command": inspect})),
            tool_step(
                "call-stale",
                "str_replace_editor",
                json!({"command":"str_replace","path":"sample.txt","old_str":"PASS","new_str":"DONE"}),
            ),
            tool_step(
                "call-edit",
                "str_replace_editor",
                json!({"command":"str_replace","path":"sample.txt","old_str":"FAIL","new_str":"PASS"}),
            ),
            tool_step("call-test", shell_name, json!({"command": check})),
            response(vec![
                CompletionDelta::AssistantText("File fixed and check passed.".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Agent::new(provider.clone(), "local", 6);
        let mut session = Session::new("Assist", tools);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let status = run_headless(
            &agent,
            &mut session,
            "repair the file".into(),
            CancellationToken::new(),
            &mut stdout,
            &mut stderr,
        )
        .await
        .unwrap();
        shell.shutdown().await;
        assert_eq!(status, 0);
        assert_eq!(
            String::from_utf8(stdout).unwrap(),
            "File fixed and check passed.\n"
        );
        let activity = String::from_utf8(stderr).unwrap();
        assert!(
            activity.contains(&format!("[tool call-inspect] {shell_name}")),
            "{activity}"
        );
        assert!(
            activity.contains(
                "[tool call-stale error] Error: expected exactly one literal match, found 0"
            ),
            "{activity}"
        );
        assert!(
            activity.contains("[tool call-edit result] Replaced 1 match at line 1"),
            "{activity}"
        );
        assert!(activity.contains("[call-test stdout] passed"), "{activity}");
        assert_eq!(
            fs::read_to_string(temp.0.join("sample.txt")).unwrap(),
            "PASS\n"
        );
        assert_eq!(session.history.len(), 11);
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 5);
        assert!(
            matches!(&requests[2].messages[5], Message::Tool { tool_call_id, content } if tool_call_id == "call-stale" && content.contains("found 0"))
        );
        for (index, call_id) in [
            (1, "call-inspect"),
            (2, "call-stale"),
            (3, "call-edit"),
            (4, "call-test"),
        ] {
            assert!(
                matches!(&requests[index].messages[index * 2 + 1], Message::Tool { tool_call_id, .. } if tool_call_id == call_id)
            );
        }
    }

    #[tokio::test]
    async fn run_headless_surfaces_persistence_failure_warning_and_continues() {
        let temp = TempWorkspace::new();
        let blocked_dir = temp.0.join("blocked-sessions");
        fs::write(&blocked_dir, "not a directory").unwrap();

        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("Success".into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]));
        let agent = Agent::new(provider, "local", 2);
        let mut session = Session::new("Assist", ToolRegistry::default()).with_persistence(
            blocked_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let status = run_headless(
            &agent,
            &mut session,
            "hello".into(),
            CancellationToken::new(),
            &mut stdout,
            &mut stderr,
        )
        .await
        .unwrap();

        assert_eq!(status, 0);
        assert_eq!(String::from_utf8(stdout).unwrap(), "Success\n");
        let err_out = String::from_utf8(stderr).unwrap();
        assert!(err_out.contains("[warning] Session persistence failed"));
        assert!(blocked_dir.is_file());
        assert!(session.log_path().is_none());
    }

    #[tokio::test]
    async fn render_events_flushes_assistant_line_before_warning() {
        let (sender, receiver) = tokio::sync::mpsc::channel(8);
        for event in [
            AgentEvent::AssistantDelta("partial".into()),
            AgentEvent::Warning("save failed".into()),
            AgentEvent::Completed,
        ] {
            sender.send(event).await.unwrap();
        }
        drop(sender);
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        render_events(receiver, &mut stdout, &mut stderr)
            .await
            .unwrap();
        assert_eq!(String::from_utf8(stdout).unwrap(), "partial\n");
        assert_eq!(
            String::from_utf8(stderr).unwrap(),
            "[warning] save failed\n"
        );
    }

    #[test]
    fn apply_resume_overrides_respects_preset_mode_and_system_prompt() {
        use super::{apply_resume_overrides, AgentMode, Overrides};

        let config = Config::load(
            None,
            Overrides {
                model: Some("local".into()),
                ..Overrides::default()
            },
        )
        .unwrap();
        let writing_prompt = config
            .resolve_preset("writing")
            .unwrap()
            .system_prompt
            .clone();

        // No overrides keep the resumed session's mode and prompt.
        let mut s =
            Session::new("saved prompt", ToolRegistry::default()).with_mode(AgentMode::Agent);
        apply_resume_overrides(&mut s, &config, None, None, None);
        assert_eq!(s.mode(), AgentMode::Agent);
        assert_eq!(s.system_prompt(), Some("saved prompt"));

        // --preset writing updates both mode and system prompt.
        let mut s =
            Session::new("saved prompt", ToolRegistry::default()).with_mode(AgentMode::Agent);
        apply_resume_overrides(&mut s, &config, None, Some("writing"), None);
        assert_eq!(s.mode(), AgentMode::Chat);
        assert_eq!(s.system_prompt(), Some(writing_prompt.as_str()));

        // --system-prompt overrides prompt while keeping saved mode.
        let mut s =
            Session::new("saved prompt", ToolRegistry::default()).with_mode(AgentMode::Chat);
        apply_resume_overrides(&mut s, &config, None, None, Some("custom"));
        assert_eq!(s.mode(), AgentMode::Chat);
        assert_eq!(s.system_prompt(), Some("custom"));

        // --mode chat --system-prompt "custom" does not overwrite "custom" with the default chat prompt.
        let mut s =
            Session::new("saved prompt", ToolRegistry::default()).with_mode(AgentMode::Agent);
        apply_resume_overrides(&mut s, &config, Some(AgentMode::Chat), None, Some("custom"));
        assert_eq!(s.mode(), AgentMode::Chat);
        assert_eq!(s.system_prompt(), Some("custom"));

        // --preset writing --mode agent applies writing's prompt and overrides mode to Agent.
        let mut s =
            Session::new("saved prompt", ToolRegistry::default()).with_mode(AgentMode::Chat);
        apply_resume_overrides(
            &mut s,
            &config,
            Some(AgentMode::Agent),
            Some("writing"),
            None,
        );
        assert_eq!(s.mode(), AgentMode::Agent);
        assert_eq!(s.system_prompt(), Some(writing_prompt.as_str()));
    }
}
