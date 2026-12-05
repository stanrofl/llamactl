use std::time::Duration;

use anyhow::{bail, Context, Result};
use async_stream::try_stream;
use async_trait::async_trait;
use eventsource_stream::{EventStreamError, Eventsource};
use futures_util::StreamExt;
use reqwest::header::ACCEPT;
use serde::Deserialize;
use serde_json::Value;

use super::{CompletionDelta, CompletionRequest, CompletionStream, FinishReason, LlmProvider};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY: usize = 2048;

pub struct ChatCompletionsProvider {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    api_key: Option<String>,
    idle_timeout: Duration,
}

/// Validates `llm.base_url` and returns its Chat Completions endpoint.
pub fn endpoint(base_url: &str) -> Result<reqwest::Url> {
    let invalid = "llm.base_url must be an HTTP(S) base URL without a query or fragment";
    let mut endpoint = reqwest::Url::parse(base_url).context("invalid llm.base_url")?;
    if !endpoint.username().is_empty() || endpoint.password().is_some() {
        bail!("llm.base_url must not contain credentials; use CYPHER_API_KEY instead");
    }
    if !matches!(endpoint.scheme(), "http" | "https")
        || endpoint.query().is_some()
        || endpoint.fragment().is_some()
    {
        bail!(invalid);
    }
    endpoint
        .path_segments_mut()
        .map_err(|_| anyhow::anyhow!(invalid))?
        .pop_if_empty()
        .push("chat")
        .push("completions");
    Ok(endpoint)
}

impl ChatCompletionsProvider {
    pub fn new(base_url: &str, api_key: Option<String>, idle_timeout: Duration) -> Result<Self> {
        Ok(Self {
            client: reqwest::Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .read_timeout(idle_timeout)
                .build()
                .context("cannot build HTTP client")?,
            endpoint: endpoint(base_url)?,
            api_key,
            idle_timeout,
        })
    }
}

#[async_trait]
impl LlmProvider for ChatCompletionsProvider {
    async fn stream(&self, request: CompletionRequest<'_>) -> Result<CompletionStream> {
        let mut builder = self
            .client
            .post(self.endpoint.clone())
            .header(ACCEPT, "text/event-stream")
            .json(&request);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let response = builder
            .send()
            .await
            .context("Chat Completions request failed")?;
        let status = response.status();
        if !status.is_success() {
            let detail = error_detail(response, self.api_key.as_deref()).await;
            bail!("Chat Completions returned HTTP {status}{detail}");
        }
        let key = self.api_key.clone();
        let idle_timeout = self.idle_timeout;
        let deltas = try_stream! {
            let mut events = Box::pin(response.bytes_stream().eventsource());
            let mut finish = None;
            while let Some(event) = events.next().await {
                let event = event.map_err(|error| match error {
                    EventStreamError::Transport(error) if error.is_timeout() => anyhow::anyhow!(
                        "Chat Completions stream stalled: no data for {idle_timeout:?} (llm.idle_timeout)"
                    ),
                    EventStreamError::Transport(error) => {
                        anyhow::Error::new(error).context("Chat Completions stream failed")
                    }
                    error => anyhow::anyhow!("invalid SSE stream: {error}"),
                })?;
                if event.data.trim() == "[DONE]" {
                    break;
                }
                if event.data.trim().is_empty() {
                    continue;
                }
                let chunk: ChatChunk = serde_json::from_str(&event.data)
                    .context("invalid JSON in Chat Completions stream")?;
                if let Some(error) = chunk.error {
                    let message = error_message(&error).unwrap_or("unknown provider error");
                    Err::<(), _>(anyhow::anyhow!(
                        "Chat Completions provider error: {}",
                        redact(message, key.as_deref())
                    ))?;
                }
                for choice in chunk.choices {
                    if choice.index != 0 || finish.is_some() {
                        Err::<(), _>(anyhow::anyhow!("unexpected Chat Completions choice after finish or with nonzero index"))?;
                    }
                    let reasoning = choice.delta.reasoning_content.or_else(|| {
                        choice.delta.reasoning.as_ref().and_then(Value::as_str).map(str::to_owned)
                    });
                    if let Some(text) = reasoning.filter(|text| !text.is_empty()) {
                        yield CompletionDelta::Reasoning(text);
                    }
                    if let Some(content) = choice.delta.content.filter(|text| !text.is_empty()) {
                        yield CompletionDelta::AssistantText(content);
                    }
                    for call in choice.delta.tool_calls {
                        if call.kind.as_deref().is_some_and(|kind| kind != "function") {
                            Err::<(), _>(anyhow::anyhow!("unsupported Chat Completions tool-call type"))?;
                        }
                        let function = call.function.unwrap_or_default();
                        yield CompletionDelta::ToolCall {
                            index: call.index,
                            id: call.id,
                            name: function.name,
                            arguments: function.arguments,
                        };
                    }
                    if let Some(reason) = choice.finish_reason {
                        finish = Some(match reason.as_str() {
                            "stop" => FinishReason::Stop,
                            "tool_calls" => FinishReason::ToolCalls,
                            _ => Err::<FinishReason, _>(anyhow::anyhow!("Chat Completions stopped with finish reason: {reason}"))?,
                        });
                    }
                }
                if let Some(usage) = chunk.usage {
                    if let Some(prompt_tokens) = usage.prompt_tokens {
                        yield CompletionDelta::Usage {
                            prompt_tokens,
                            completion_tokens: usage.completion_tokens,
                        };
                    }
                }
            }
            // Some servers close the stream after the finish reason without sending [DONE].
            let reason = finish.context("Chat Completions stream ended without a finish reason")?;
            yield CompletionDelta::Finished(reason);
        };
        Ok(Box::pin(deltas))
    }
}

async fn error_detail(mut response: reqwest::Response, key: Option<&str>) -> String {
    let mut body = Vec::new();
    while body.len() < MAX_ERROR_BODY {
        match response.chunk().await {
            Ok(Some(chunk)) => body.extend_from_slice(&chunk),
            _ => break,
        }
    }
    body.truncate(MAX_ERROR_BODY);
    let text = String::from_utf8_lossy(&body);
    let message = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(error_message)
                .or_else(|| error_message(&value))
                .map(str::to_owned)
        })
        .unwrap_or_else(|| text.split_whitespace().collect::<Vec<_>>().join(" "));
    if message.is_empty() {
        String::new()
    } else {
        format!(": {}", redact(&message, key))
    }
}

fn error_message(error: &Value) -> Option<&str> {
    error
        .get("message")
        .or_else(|| error.get("detail"))
        .and_then(Value::as_str)
        .or_else(|| error.as_str())
}

fn redact(message: &str, key: Option<&str>) -> String {
    match key {
        Some(secret) if !secret.is_empty() => message.replace(secret, "[redacted]"),
        _ => message.to_owned(),
    }
}

#[derive(Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    error: Option<Value>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Usage {
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    delta: ChoiceDelta,
    finish_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct ChoiceDelta {
    content: Option<String>,
    reasoning_content: Option<String>,
    // Some servers name the field `reasoning`; it is not always a string.
    reasoning: Option<Value>,
    #[serde(default)]
    tool_calls: Vec<CallDelta>,
}

#[derive(Deserialize)]
struct CallDelta {
    index: usize,
    id: Option<String>,
    #[serde(rename = "type")]
    kind: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Default, Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;
    use crate::llm::Message;

    const IDLE: Duration = Duration::from_secs(10);

    fn request() -> CompletionRequest<'static> {
        static MESSAGES: LazyLock<Vec<Message>> = LazyLock::new(|| {
            vec![Message::User {
                content: "hello".into(),
            }]
        });
        CompletionRequest {
            model: "local",
            messages: &MESSAGES,
            tools: &[],
            stream: true,
        }
    }

    #[test]
    fn constructor_rejects_url_credentials_without_leaking_them() {
        let error =
            ChatCompletionsProvider::new("https://user:a-secret@example.test/v1", None, IDLE)
                .err()
                .expect("embedded credentials must be rejected");
        assert!(error.to_string().contains("credentials"));
        assert!(!error.to_string().contains("a-secret"));
    }

    fn frame(chunk: Value) -> Vec<u8> {
        format!("data: {chunk}\r\n\r\n").into_bytes()
    }

    async fn serve_once(
        status: &'static str,
        frames: Vec<Vec<u8>>,
    ) -> (String, tokio::task::JoinHandle<(String, Value)>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local listener");
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept request");
            let mut request = Vec::new();
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let mut buffer = [0; 1024];
                let length = socket
                    .read(&mut buffer)
                    .await
                    .expect("read request headers");
                assert!(length > 0 && request.len() < 16_384);
                request.extend_from_slice(&buffer[..length]);
            }
            let header_end = request
                .windows(4)
                .position(|bytes| bytes == b"\r\n\r\n")
                .unwrap()
                + 4;
            let headers = String::from_utf8(request[..header_end].to_vec()).unwrap();
            let body_length = headers
                .lines()
                .find_map(|line| {
                    line.split_once(':').and_then(|(name, value)| {
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                })
                .expect("request content length");
            while request.len() < header_end + body_length {
                let mut buffer = [0; 1024];
                let length = socket.read(&mut buffer).await.expect("read request body");
                assert!(length > 0 && request.len() < 16_384);
                request.extend_from_slice(&buffer[..length]);
            }
            let body =
                serde_json::from_slice(&request[header_end..header_end + body_length]).unwrap();
            let response = format!("HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response headers");
            for payload in frames {
                if socket
                    .write_all(format!("{:X}\r\n", payload.len()).as_bytes())
                    .await
                    .is_err()
                    || socket.write_all(&payload).await.is_err()
                    || socket.write_all(b"\r\n").await.is_err()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            let _ = socket.write_all(b"0\r\n\r\n").await;
            (headers, body)
        });
        (format!("http://{address}/v1"), server)
    }

    #[tokio::test]
    async fn parses_split_utf8_and_fragmented_tool_calls() {
        let text = frame(
            serde_json::json!({"choices": [{"index": 0, "delta": {"content": "hé"}, "finish_reason": null}]}),
        );
        let split = text.iter().position(|byte| *byte == 0xc3).unwrap() + 1;
        let frames = vec![
            text[..split].to_vec(),
            text[split..].to_vec(),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call-", "type": "function", "function": {"name": "mo", "arguments": "{\"number\":"}}]}, "finish_reason": null}]}),
            ),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "call-2", "type": "function", "function": {"name": "other", "arguments": "{}"}}]}, "finish_reason": null}]}),
            ),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "1", "function": {"name": "ck", "arguments": "1}"}}]}, "finish_reason": null}]}),
            ),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
            ),
            b"data: [DONE]\r\n\r\n".to_vec(),
        ];
        let (url, server) = serve_once("200 OK", frames).await;
        let provider = ChatCompletionsProvider::new(&format!("{url}/"), None, IDLE).unwrap();
        let tools = [crate::tools::ToolDefinition::new(
            "mock",
            "Inspect a file",
            serde_json::json!({"type": "object"}),
        )];
        let completion = CompletionRequest {
            tools: &tools,
            ..request()
        };
        let events = provider
            .stream(completion)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let events: Vec<_> = events.into_iter().collect::<Result<_>>().unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("hé".into()),
                CompletionDelta::ToolCall {
                    index: 0,
                    id: Some("call-".into()),
                    name: Some("mo".into()),
                    arguments: Some("{\"number\":".into())
                },
                CompletionDelta::ToolCall {
                    index: 1,
                    id: Some("call-2".into()),
                    name: Some("other".into()),
                    arguments: Some("{}".into())
                },
                CompletionDelta::ToolCall {
                    index: 0,
                    id: Some("1".into()),
                    name: Some("ck".into()),
                    arguments: Some("1}".into())
                },
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]
        );
        let (headers, body) = server.await.unwrap();
        assert!(headers.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(!headers.to_ascii_lowercase().contains("authorization:"));
        assert_eq!(body["model"], "local");
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["tools"][0]["function"]["name"], "mock");
        assert_eq!(body["stream"], true);
    }

    #[tokio::test]
    async fn parses_reasoning_from_either_field_name() {
        let frames = vec![
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"reasoning_content": "think "}, "finish_reason": null}]}),
            ),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"reasoning": "more", "content": ""}, "finish_reason": null}]}),
            ),
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"reasoning": {"summary": []}, "content": "answer"}, "finish_reason": "stop"}]}),
            ),
            b"data: [DONE]\r\n\r\n".to_vec(),
        ];
        let (url, server) = serve_once("200 OK", frames).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let events: Vec<_> = events.into_iter().collect::<Result<_>>().unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::Reasoning("think ".into()),
                CompletionDelta::Reasoning("more".into()),
                CompletionDelta::AssistantText("answer".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn accepts_a_finished_stream_without_done_and_rejects_unfinished_or_http_errors() {
        let (url, server) = serve_once("200 OK", vec![frame(serde_json::json!({"choices": [{"delta": {"content": "partial"}, "finish_reason": "stop"}]}))]).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let events: Vec<_> = events.into_iter().collect::<Result<_>>().unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("partial".into()),
                CompletionDelta::Finished(FinishReason::Stop)
            ]
        );
        server.await.unwrap();

        let (url, server) = serve_once("200 OK", vec![frame(serde_json::json!({"choices": [{"delta": {"content": "partial"}, "finish_reason": null}]}))]).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("without a finish reason"));
        server.await.unwrap();

        let (url, server) = serve_once("401 Unauthorized", vec![]).await;
        let provider = ChatCompletionsProvider::new(&url, Some("a-secret".into()), IDLE).unwrap();
        let error = match provider.stream(request()).await {
            Ok(_) => panic!("expected HTTP error"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("401"));
        let (headers, _) = server.await.unwrap();
        assert!(headers
            .to_ascii_lowercase()
            .contains("authorization: bearer a-secret"));
    }

    #[tokio::test]
    async fn redacts_provider_errors_and_rejects_bad_finish_reason() {
        let (url, server) = serve_once(
            "200 OK",
            vec![frame(
                serde_json::json!({"error": {"message": "invalid a-secret"}}),
            )],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, Some("a-secret".into()), IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let error = events.last().unwrap().as_ref().unwrap_err().to_string();
        assert!(error.contains("[redacted]"));
        assert!(!error.contains("a-secret"));
        server.await.unwrap();

        let (url, server) = serve_once(
            "200 OK",
            vec![frame(
                serde_json::json!({"choices": [{"delta": {}, "finish_reason": "length"}]}),
            )],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("length"));
        server.await.unwrap();

        let (url, server) = serve_once("200 OK", vec![b"data: {not JSON}\r\n\r\n".to_vec()]).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(events
            .last()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("invalid JSON"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn http_errors_include_the_redacted_provider_message() {
        let (url, server) = serve_once(
            "400 Bad Request",
            vec![br#"{"error":{"message":"context size exceeded for a-secret"}}"#.to_vec()],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, Some("a-secret".into()), IDLE).unwrap();
        let error = match provider.stream(request()).await {
            Ok(_) => panic!("expected HTTP error"),
            Err(error) => format!("{error:#}"),
        };
        assert!(
            error.contains("HTTP 400") && error.contains("context size exceeded for [redacted]"),
            "{error}"
        );
        assert!(!error.contains("a-secret"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn parses_usage_prompt_tokens_when_reported() {
        let frames = vec![
            frame(
                serde_json::json!({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}),
            ),
            frame(
                serde_json::json!({"choices": [], "usage": {"prompt_tokens": 345, "completion_tokens": 12}}),
            ),
            b"data: [DONE]\r\n\r\n".to_vec(),
        ];
        let (url, server) = serve_once("200 OK", frames).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let events: Vec<_> = events.into_iter().collect::<Result<_>>().unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("hi".into()),
                CompletionDelta::Usage {
                    prompt_tokens: 345,
                    completion_tokens: Some(12),
                },
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_stalled_stream_fails_after_the_idle_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = [0; 16_384];
            let _ = socket.read(&mut buffer).await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_secs(10)).await;
        });
        let provider = ChatCompletionsProvider::new(
            &format!("http://{address}/v1"),
            None,
            Duration::from_millis(300),
        )
        .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(5), async {
            match provider.stream(request()).await {
                Ok(stream) => stream
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .find_map(Result::err),
                Err(error) => Some(error),
            }
        })
        .await
        .expect("the idle timeout must end a stalled stream")
        .expect("a stalled stream must fail");
        assert!(
            format!("{error:#}").contains("llm.idle_timeout"),
            "{error:#}"
        );
        server.abort();
    }
}
