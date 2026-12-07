pub mod editor;
pub mod search;
pub mod shell;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{bail, Result};
use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Debug, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    kind: String,
    function: FunctionDefinition,
}

impl ToolDefinition {
    pub fn new(name: &str, description: &str, parameters: Value) -> Self {
        Self {
            kind: "function".to_owned(),
            function: FunctionDefinition {
                name: name.to_owned(),
                description: description.to_owned(),
                parameters,
            },
        }
    }

    pub fn name(&self) -> &str {
        &self.function.name
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FunctionDefinition {
    name: String,
    description: String,
    parameters: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputStream {
    Stdout,
    Stderr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutput {
    pub stream: OutputStream,
    pub chunk: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolResponse {
    pub content: String,
    pub is_error: bool,
    pub diff: Option<String>,
}

impl ToolResponse {
    pub fn success(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            diff: None,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            diff: None,
        }
    }

    pub fn with_diff(mut self, diff: impl Into<String>) -> Self {
        self.diff = Some(diff.into());
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolResult {
    pub call_id: String,
    pub content: String,
    pub is_error: bool,
    pub diff: Option<String>,
}

#[derive(Debug)]
pub enum ToolError {
    Recoverable(String),
    Fatal(anyhow::Error),
    SandboxDenied {
        message: String,
        summary: String,
        session_pattern: String,
    },
    ApprovalRequired {
        message: String,
        summary: String,
        detail: Option<String>,
        session_pattern: String,
    },
}

pub struct ToolContext {
    pub cancellation: CancellationToken,
    pub output: mpsc::Sender<ToolOutput>,
    pub escalated: bool,
}

impl ToolContext {
    pub fn new(cancellation: CancellationToken, output: mpsc::Sender<ToolOutput>) -> Self {
        Self {
            cancellation,
            output,
            escalated: false,
        }
    }

    pub async fn emit(&self, stream: OutputStream, chunk: impl Into<String>) -> Result<()> {
        tokio::select! {
            biased;
            _ = self.cancellation.cancelled() => bail!("tool call cancelled"),
            sent = self.output.send(ToolOutput { stream, chunk: chunk.into() }) => {
                sent.map_err(|_| anyhow::anyhow!("tool output consumer closed"))
            }
        }
    }
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn definition(&self) -> ToolDefinition;
    /// Whether calls must be approved when the agent has an approver.
    fn requires_approval(&self) -> bool {
        false
    }
    async fn execute(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolResponse, ToolError>;
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    definitions: Vec<ToolDefinition>,
}

impl ToolRegistry {
    pub fn register(&mut self, tool: Arc<dyn Tool>) -> Result<()> {
        let name = tool.definition().name().to_owned();
        if self.tools.contains_key(&name) {
            bail!("tool registered twice: {name}");
        }
        self.tools.insert(name, tool);
        self.definitions = self.tools.values().map(|tool| tool.definition()).collect();
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    pub fn definitions(&self) -> &[ToolDefinition] {
        &self.definitions
    }
}
