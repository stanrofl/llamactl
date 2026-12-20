use std::fmt;

use serde_json::Value;

use crate::llm::ToolCall;
use crate::tools::{OutputStream, ToolResult};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentError {
    Llm(String),
    ToolRuntime(String),
    Runtime(String),
    MaxIterations(usize),
}

impl fmt::Display for AgentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Llm(message) => write!(formatter, "LLM error: {message}"),
            Self::ToolRuntime(message) => write!(formatter, "tool runtime error: {message}"),
            Self::Runtime(message) => write!(formatter, "runtime error: {message}"),
            Self::MaxIterations(limit) => {
                write!(formatter, "maximum of {limit} LLM requests reached")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AgentEvent {
    AssistantDelta(String),
    ReasoningDelta(String),
    ToolStarted(ToolCall),
    ToolOutput {
        call_id: String,
        stream: OutputStream,
        chunk: String,
    },
    ToolFinished(ToolResult),
    Status(String),
    Warning(String),
    Error(AgentError),
    Cancelled,
    Completed,
}

/// Display form of a call: the tool name plus its `command` and `path` arguments when present.
pub fn describe_call(call: &ToolCall) -> String {
    let name = &call.function.name;
    let summary = serde_json::from_str::<Value>(&call.function.arguments)
        .ok()
        .and_then(|arguments| {
            let object = arguments.as_object()?;
            let parts: Vec<_> = ["command", "path"]
                .into_iter()
                .filter_map(|key| object.get(key).and_then(Value::as_str))
                .collect();
            Some(parts.join(" "))
        })
        .filter(|summary| !summary.trim().is_empty());
    match summary {
        Some(summary) => format!("{name}: {summary}"),
        None => {
            let arguments = &call.function.arguments;
            let mut end = arguments.len().min(200);
            while !arguments.is_char_boundary(end) {
                end -= 1;
            }
            format!("{name} {}", &arguments[..end])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::describe_call;
    use crate::llm::ToolCall;

    #[test]
    fn describes_commands_and_paths_for_display() {
        let call = |arguments: &str| ToolCall::new("id".into(), "tool".into(), arguments.into());
        assert_eq!(
            describe_call(&call(r#"{"command":"cargo test"}"#)),
            "tool: cargo test"
        );
        assert_eq!(
            describe_call(&call(
                r#"{"command":"view","path":"src/lib.rs","start_line":2}"#
            )),
            "tool: view src/lib.rs"
        );
        assert_eq!(
            describe_call(&call(r#"{"other":1}"#)),
            r#"tool {"other":1}"#
        );
    }
}
