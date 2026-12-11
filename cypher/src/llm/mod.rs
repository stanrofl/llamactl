pub mod chat_completions;

use anyhow::Result;
use async_trait::async_trait;
use futures_util::stream::BoxStream;
use serde::{Deserialize, Serialize};

use crate::tools::ToolDefinition;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

impl ToolCall {
    pub fn new(id: String, name: String, arguments: String) -> Self {
        Self {
            id,
            kind: "function".to_owned(),
            function: FunctionCall { name, arguments },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CompletionRequest<'a> {
    pub model: &'a str,
    pub messages: &'a [Message],
    #[serde(skip_serializing_if = "no_tools")]
    pub tools: &'a [ToolDefinition],
    pub stream: bool,
}

fn no_tools(tools: &&[ToolDefinition]) -> bool {
    tools.is_empty()
}

#[derive(Clone, Debug, PartialEq)]
pub enum CompletionDelta {
    AssistantText(String),
    Reasoning(String),
    ToolCall {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: Option<String>,
    },
    Usage {
        prompt_tokens: usize,
        completion_tokens: Option<usize>,
    },
    Finished(FinishReason),
}

#[derive(Clone, Debug, PartialEq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
}

pub type CompletionStream = BoxStream<'static, Result<CompletionDelta>>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn stream(&self, request: CompletionRequest<'_>) -> Result<CompletionStream>;
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{CompletionRequest, Message, ToolCall};
    use crate::tools::ToolDefinition;

    #[test]
    fn serializes_tool_call_history_and_definitions() {
        let call = ToolCall::new("call-7".into(), "example".into(), "{\"path\":\"a\"}".into());
        let messages = vec![
            Message::Assistant {
                content: None,
                reasoning_content: Some("plan".into()),
                tool_calls: vec![call],
            },
            Message::Tool {
                tool_call_id: "call-7".into(),
                content: "done".into(),
            },
            Message::Assistant {
                content: Some("finished".into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
        ];
        let tools = vec![ToolDefinition::new(
            "example",
            "An example tool",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        )];
        let request = CompletionRequest {
            model: "local",
            messages: &messages,
            tools: &tools,
            stream: true,
        };
        let value = serde_json::to_value(request).expect("serializable request");
        assert_eq!(value["messages"][0]["tool_calls"][0]["type"], "function");
        assert_eq!(value["messages"][0]["content"], serde_json::Value::Null);
        assert_eq!(value["messages"][0]["reasoning_content"], "plan");
        assert_eq!(value["messages"][1]["role"], "tool");
        assert_eq!(value["messages"][1]["tool_call_id"], "call-7");
        assert!(value["messages"][2].get("reasoning_content").is_none());
        assert!(value["messages"][2].get("tool_calls").is_none());
        assert_eq!(value["tools"][0]["function"]["name"], "example");
        assert_eq!(value["stream"], true);
    }

    #[test]
    fn omits_tool_definitions_when_none_are_registered() {
        let request = CompletionRequest {
            model: "local",
            messages: &[],
            tools: &[],
            stream: true,
        };
        assert!(serde_json::to_value(request)
            .unwrap()
            .get("tools")
            .is_none());
    }
}
