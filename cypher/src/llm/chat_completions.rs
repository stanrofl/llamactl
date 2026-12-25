use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use async_stream::try_stream;
use async_trait::async_trait;
use eventsource_stream::{EventStreamError, Eventsource};
use futures_util::StreamExt;
use reqwest::header::{ACCEPT, RETRY_AFTER};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    CompletionDelta, CompletionRequest, CompletionStream, FinishReason, LlmProvider, Message,
};
use crate::tools::ToolDefinition;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY: usize = 2048;
const MAX_RETRIES: u32 = 3;
const DEFAULT_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
const MAX_RETRY_DELAY: Duration = Duration::from_secs(5);

#[derive(Serialize)]
struct WireStreamOptions {
    include_usage: bool,
}

#[derive(Serialize)]
struct WireCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "no_tools")]
    tools: &'a [ToolDefinition],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<WireStreamOptions>,
}

fn no_tools(tools: &&[ToolDefinition]) -> bool {
    tools.is_empty()
}

pub struct ChatCompletionsProvider {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    api_key: Option<String>,
    idle_timeout: Duration,
    retry_base_delay: Duration,
    send_stream_options: AtomicBool,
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
            retry_base_delay: DEFAULT_RETRY_BASE_DELAY,
            send_stream_options: AtomicBool::new(true),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_retry_base_delay(mut self, delay: Duration) -> Self {
        self.retry_base_delay = delay;
        self
    }
}

#[async_trait]
impl LlmProvider for ChatCompletionsProvider {
    async fn stream(&self, request: CompletionRequest<'_>) -> Result<CompletionStream> {
        let mut include_stream_options =
            request.stream && self.send_stream_options.load(Ordering::Relaxed);
        let mut retries = 0u32;
        let response = loop {
            let wire_request = WireCompletionRequest {
                model: request.model,
                messages: request.messages,
                tools: request.tools,
                stream: request.stream,
                stream_options: include_stream_options.then_some(WireStreamOptions {
                    include_usage: true,
                }),
            };
            let mut builder = self
                .client
                .post(self.endpoint.clone())
                .header(ACCEPT, "text/event-stream")
                .json(&wire_request);
            if let Some(key) = &self.api_key {
                builder = builder.bearer_auth(key);
            }
            let response = match builder.send().await {
                Ok(response) => response,
                Err(error)
                    if (error.is_connect() || error.is_request()) && retries < MAX_RETRIES =>
                {
                    let delay = backoff_delay(self.retry_base_delay, retries);
                    retries += 1;
                    tokio::time::sleep(delay).await;
                    continue;
                }
                Err(error) => return Err(error).context("Chat Completions request failed"),
            };
            let status = response.status();
            if status.is_success() {
                break response;
            }
            if is_retryable_status(status) && retries < MAX_RETRIES {
                let delay = retry_delay(response.headers(), self.retry_base_delay, retries);
                retries += 1;
                tokio::time::sleep(delay).await;
                continue;
            }
            let detail = error_detail(response, self.api_key.as_deref()).await;
            if status == StatusCode::BAD_REQUEST
                && include_stream_options
                && detail.to_ascii_lowercase().contains("stream_options")
            {
                self.send_stream_options.store(false, Ordering::Relaxed);
                include_stream_options = false;
                continue;
            }
            bail!("Chat Completions returned HTTP {status}{detail}");
        };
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
                    if choice.index != 0 {
                        Err::<(), _>(anyhow::anyhow!("unexpected Chat Completions choice with nonzero index"))?;
                    }
                    let reasoning = choice
                        .delta
                        .reasoning_content
                        .or_else(|| {
                            choice
                                .delta
                                .reasoning
                                .as_ref()
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        })
                        .filter(|text| !text.is_empty());
                    let content = choice.delta.content.filter(|text| !text.is_empty());
                    let finish_reason = choice
                        .finish_reason
                        .as_deref()
                        .filter(|reason| !reason.is_empty());
                    if finish.is_some() {
                        if reasoning.is_some()
                            || content.is_some()
                            || !choice.delta.tool_calls.is_empty()
                            || finish_reason.is_some()
                        {
                            Err::<(), _>(anyhow::anyhow!("unexpected Chat Completions choice after finish"))?;
                        }
                        continue;
                    }
                    if let Some(text) = reasoning {
                        yield CompletionDelta::Reasoning(text);
                    }
                    if let Some(text) = content {
                        yield CompletionDelta::AssistantText(text);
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
                    if let Some(reason) = finish_reason {
                        finish = Some(match reason {
                            "stop" => FinishReason::Stop,
                            "tool_calls" => FinishReason::ToolCalls,
                            "length" => FinishReason::Length,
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

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn backoff_delay(base: Duration, attempt: u32) -> Duration {
    let shift = attempt.min(10);
    base.saturating_mul(1u32 << shift).min(MAX_RETRY_DELAY)
}

fn retry_delay(headers: &reqwest::header::HeaderMap, base: Duration, attempt: u32) -> Duration {
    if let Some(secs) = headers
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|raw| raw.trim().parse::<u64>().ok())
    {
        return Duration::from_secs(secs.min(10));
    }
    backoff_delay(base, attempt)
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
        static MESSAGES: LazyLock<Vec<Message>> =
            LazyLock::new(|| vec![Message::User("hello".into())]);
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
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn disables_stream_options_after_400_rejection_and_retries() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for attempt in 0..3 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut req = Vec::new();
                while !req.windows(4).any(|b| b == b"\r\n\r\n") {
                    let mut buf = [0; 1024];
                    let n = socket.read(&mut buf).await.unwrap();
                    req.extend_from_slice(&buf[..n]);
                }
                let header_end = req.windows(4).position(|b| b == b"\r\n\r\n").unwrap() + 4;
                let headers = String::from_utf8(req[..header_end].to_vec()).unwrap();
                let body_len = headers
                    .lines()
                    .find_map(|line| {
                        line.split_once(':').and_then(|(k, v)| {
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().unwrap())
                        })
                    })
                    .unwrap();
                while req.len() < header_end + body_len {
                    let mut buf = [0; 1024];
                    let n = socket.read(&mut buf).await.unwrap();
                    req.extend_from_slice(&buf[..n]);
                }
                let body: Value =
                    serde_json::from_slice(&req[header_end..header_end + body_len]).unwrap();
                bodies.push(body);
                if attempt == 0 {
                    let err = br#"{"error":{"message":"Unknown field: stream_options"}}"#;
                    let resp = format!(
                        "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        err.len()
                    );
                    socket.write_all(resp.as_bytes()).await.unwrap();
                    socket.write_all(err).await.unwrap();
                } else {
                    let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                    socket.write_all(resp.as_bytes()).await.unwrap();
                    let payload = frame(serde_json::json!({
                        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]
                    }));
                    socket
                        .write_all(format!("{:X}\r\n", payload.len()).as_bytes())
                        .await
                        .unwrap();
                    socket.write_all(&payload).await.unwrap();
                    socket.write_all(b"\r\n0\r\n\r\n").await.unwrap();
                }
            }
            bodies
        });

        let provider =
            ChatCompletionsProvider::new(&format!("http://{address}/v1"), None, IDLE).unwrap();
        let events1: Vec<_> = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(
            events1,
            vec![
                CompletionDelta::AssistantText("ok".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );
        let events2: Vec<_> = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(
            events2,
            vec![
                CompletionDelta::AssistantText("ok".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );

        let bodies = server.await.unwrap();
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[0]["stream_options"]["include_usage"], true);
        assert!(bodies[1].get("stream_options").is_none());
        assert!(bodies[2].get("stream_options").is_none());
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
                serde_json::json!({"choices": [{"delta": {}, "finish_reason": "content_filter"}]}),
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
            .contains("content_filter"));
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

    #[tokio::test]
    async fn accepts_length_finish_reason() {
        let (url, server) = serve_once(
            "200 OK",
            vec![frame(serde_json::json!({
                "choices": [{"index": 0, "delta": {"content": "cut off"}, "finish_reason": "length"}]
            }))],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events: Vec<_> = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("cut off".into()),
                CompletionDelta::Finished(FinishReason::Length),
            ]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn retries_transient_503_and_429_and_does_not_retry_401() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for attempt in 0..3 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0; 4096];
                let _ = socket.read(&mut buf).await;
                match attempt {
                    0 => {
                        socket
                            .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await
                            .unwrap();
                    }
                    1 => {
                        socket
                            .write_all(b"HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await
                            .unwrap();
                    }
                    _ => {
                        socket
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                            .await
                            .unwrap();
                        let payload = frame(serde_json::json!({
                            "choices": [{"index": 0, "delta": {"content": "recovered"}, "finish_reason": "stop"}]
                        }));
                        socket
                            .write_all(format!("{:X}\r\n", payload.len()).as_bytes())
                            .await
                            .unwrap();
                        socket.write_all(&payload).await.unwrap();
                        socket.write_all(b"\r\n0\r\n\r\n").await.unwrap();
                    }
                }
            }
        });

        let provider = ChatCompletionsProvider::new(&format!("http://{address}/v1"), None, IDLE)
            .unwrap()
            .with_retry_base_delay(Duration::from_millis(1));
        let events: Vec<_> = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("recovered".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );
        server.await.unwrap();

        // 401 should fail immediately on first attempt without opening a second connection.
        let (url, server) = serve_once("401 Unauthorized", vec![]).await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE)
            .unwrap()
            .with_retry_base_delay(Duration::from_millis(1));
        assert!(provider.stream(request()).await.is_err());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn allows_trailing_empty_choice_and_empty_finish_reason_but_rejects_post_finish_delta() {
        let (url, server) = serve_once(
            "200 OK",
            vec![
                frame(serde_json::json!({
                    "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": ""}]
                })),
                frame(serde_json::json!({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                })),
                frame(serde_json::json!({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": null}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3}
                })),
            ],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let events: Vec<_> = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(
            events,
            vec![
                CompletionDelta::AssistantText("hi".into()),
                CompletionDelta::Usage {
                    prompt_tokens: 12,
                    completion_tokens: Some(3),
                },
                CompletionDelta::Finished(FinishReason::Stop),
            ]
        );
        server.await.unwrap();

        let (url, server) = serve_once(
            "200 OK",
            vec![
                frame(serde_json::json!({
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                })),
                frame(serde_json::json!({
                    "choices": [{"index": 0, "delta": {"content": "late"}, "finish_reason": null}]
                })),
            ],
        )
        .await;
        let provider = ChatCompletionsProvider::new(&url, None, IDLE).unwrap();
        let err = provider
            .stream(request())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()
            .unwrap_err();
        assert!(err.to_string().contains("after finish"), "{err}");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn does_not_retry_pre_header_read_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempts_server = attempts.clone();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            attempts_server.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(300)).await;
            drop(socket);
        });
        let provider = ChatCompletionsProvider::new(
            &format!("http://{address}/v1"),
            None,
            Duration::from_millis(100),
        )
        .unwrap()
        .with_retry_base_delay(Duration::from_millis(1));
        assert!(provider.stream(request()).await.is_err());
        server.await.unwrap();
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
