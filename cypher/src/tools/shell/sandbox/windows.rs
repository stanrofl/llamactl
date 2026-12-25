use anyhow::Result;
use tokio::process::Command;

use super::{SandboxPolicy, SandboxRunner};

pub struct WindowsSandboxRunner;

impl SandboxRunner for WindowsSandboxRunner {
    fn command(&self, program: &str, args: &[&str], _policy: &SandboxPolicy) -> Result<Command> {
        let mut command = Command::new(program);
        command.args(args);
        Ok(command)
    }

    fn enforces_os_sandbox(&self) -> bool {
        false
    }
}
