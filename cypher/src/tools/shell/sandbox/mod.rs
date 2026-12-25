#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

use std::path::PathBuf;

use anyhow::Result;
use tokio::process::Command;

use crate::config::SandboxMode;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxPolicy {
    pub workspace_root: PathBuf,
    pub allow_network: bool,
    pub allow_write: bool,
}

impl SandboxPolicy {
    pub fn from_mode(mode: SandboxMode, workspace_root: PathBuf) -> Option<Self> {
        match mode {
            SandboxMode::Off => None,
            SandboxMode::ReadOnly => Some(Self {
                workspace_root,
                allow_network: false,
                allow_write: false,
            }),
            SandboxMode::WorkspaceWrite => Some(Self {
                workspace_root,
                allow_network: false,
                allow_write: true,
            }),
        }
    }
}

pub trait SandboxRunner: Send + Sync {
    fn command(&self, program: &str, args: &[&str], policy: &SandboxPolicy) -> Result<Command>;

    fn enforces_os_sandbox(&self) -> bool {
        true
    }
}

pub fn os_sandbox_supported() -> bool {
    cfg!(any(target_os = "macos", target_os = "linux"))
}

pub fn default_runner() -> Box<dyn SandboxRunner> {
    #[cfg(target_os = "macos")]
    {
        Box::new(macos::MacosSandboxRunner)
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(linux::LinuxSandboxRunner)
    }
    #[cfg(windows)]
    {
        Box::new(windows::WindowsSandboxRunner)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        Box::new(PassthroughRunner)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
struct PassthroughRunner;

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
impl SandboxRunner for PassthroughRunner {
    fn command(&self, program: &str, args: &[&str], _policy: &SandboxPolicy) -> Result<Command> {
        let mut cmd = Command::new(program);
        cmd.args(args);
        Ok(cmd)
    }

    fn enforces_os_sandbox(&self) -> bool {
        false
    }
}

/// Returns `true` when non-zero command output looks like a sandbox permission or network block.
pub fn is_sandbox_denial(output: &str, exit_code: i32) -> bool {
    if exit_code == 0 {
        return false;
    }
    let lower = output.to_ascii_lowercase();
    [
        "operation not permitted",
        "permission denied",
        "read-only file system",
        "could not resolve",
        "couldn't resolve",
        "temporary failure in name resolution",
        "name or service not known",
        "network is unreachable",
        "network is down",
        "failed to connect",
        "os error 1)",
        "os error 13)",
        "os error 30)",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}
