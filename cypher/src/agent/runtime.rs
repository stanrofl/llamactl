use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use futures_util::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::compact;
use super::events::{describe_call, AgentError, AgentEvent};
use super::session::Session;
use crate::llm::{
    CompletionDelta, CompletionRequest, FinishReason, LlmProvider, Message, ToolCall, UserPrompt,
};
use crate::tools::{ToolContext, ToolError, ToolOutput, ToolResponse, ToolResult};

const NOT_RUN: &str = "Error: not run because the turn ended before this call started.";
const INTERRUPTED: &str = "Error: cancelled while running; the call may have partially completed.";
const NO_REPLY: &str = "(No reply: the previous turn ended before the assistant responded.)";
const DECLINED: &str = "Error: the user declined to run this call.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowForSession,
    Deny,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApprovalKind {
    PreCall,
    SandboxEscalation,
    OutsideWorkspace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalPrompt {
    pub call: ToolCall,
    pub kind: ApprovalKind,
    pub summary: String,
    pub detail: Option<String>,
    pub session_pattern: String,
}

/// Decides whether a call or escalation may run.
#[async_trait]
pub trait Approver: Send + Sync {
    async fn approve(&self, prompt: &ApprovalPrompt) -> ApprovalDecision;
}

pub struct Agent {
    provider: Arc<dyn LlmProvider>,
    model: RwLock<String>,
    max_iterations: usize,
    history_budget: Option<usize>,
    context_window: Option<usize>,
    approver: Option<Arc<dyn Approver>>,
    confirm_precall: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TurnOutcome {
    Completed,
    Cancelled,
}

enum StepError {
    Cancelled,
    Failed(AgentError),
}

type StepResult<T> = Result<T, StepError>;

#[derive(Default)]
struct CallParts {
    id: String,
    name: String,
    arguments: String,
}

struct Reply {
    content: Option<String>,
    reasoning: Option<String>,
    calls: Vec<ToolCall>,
    usage: Option<(usize, Option<usize>)>,
    finish: FinishReason,
    dropped_incomplete_calls: bool,
}

impl Agent {
    pub fn new(
        provider: Arc<dyn LlmProvider>,
        model: impl Into<String>,
        max_iterations: usize,
    ) -> Self {
        Self {
            provider,
            model: RwLock::new(model.into()),
            max_iterations,
            history_budget: None,
            context_window: None,
            approver: None,
            confirm_precall: false,
        }
    }

    pub fn provider(&self) -> &Arc<dyn LlmProvider> {
        &self.provider
    }

    pub fn model(&self) -> String {
        self.model.read().unwrap().clone()
    }

    pub fn set_model(&self, model: impl Into<String>) {
        *self.model.write().unwrap() = model.into();
    }

    pub fn context_window(&self) -> Option<usize> {
        self.context_window
    }

    /// Asks `approver` before each call to a tool that requires approval (and on escalations).
    pub fn with_approver(mut self, approver: Arc<dyn Approver>) -> Self {
        self.approver = Some(approver);
        self.confirm_precall = true;
        self
    }

    pub fn with_precall_confirmation(mut self, confirm: bool) -> Self {
        self.confirm_precall = confirm;
        self
    }

    /// Trims history before each request once it exceeds `bytes`; see [`Session::fit_history`].
    pub fn with_history_budget(mut self, bytes: usize) -> Self {
        self.history_budget = Some(bytes);
        self
    }

    /// Enables token-aware automatic compaction at 85% of `context_window`.
    pub fn with_context_window(mut self, context_window: usize) -> Self {
        self.context_window = Some(context_window);
        self
    }

    pub async fn run_turn(
        &self,
        session: &mut Session,
        prompt: impl Into<UserPrompt>,
        events: mpsc::Sender<AgentEvent>,
        cancellation: CancellationToken,
    ) -> Result<TurnOutcome, AgentError> {
        let prompt = prompt.into();
        let result = if cancellation.is_cancelled() {
            Err(StepError::Cancelled)
        } else if prompt.content.trim().is_empty() {
            Err(StepError::Failed(AgentError::Runtime(
                "task must not be empty".into(),
            )))
        } else {
            // Reasoning is replayed only within the tool loop of the turn that produced it.
            for message in &mut session.history {
                if let Message::Assistant {
                    reasoning_content, ..
                } = message
                {
                    *reasoning_content = None;
                }
            }
            // An unanswered turn leaves a trailing user message; keep roles alternating.
            if matches!(session.history.last(), Some(Message::User(_))) {
                session.push_message(Message::Assistant {
                    content: Some(NO_REPLY.into()),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                });
            }
            session.push_message(Message::User(prompt));
            flush_persistence_warning(session, &events).await;
            self.run_inner(session, &events, &cancellation).await
        };

        flush_persistence_warning(session, &events).await;
        let terminal = match &result {
            Ok(TurnOutcome::Completed) => AgentEvent::Completed,
            Ok(TurnOutcome::Cancelled) | Err(StepError::Cancelled) => AgentEvent::Cancelled,
            Err(StepError::Failed(error)) => AgentEvent::Error(error.clone()),
        };
        let _ = events.send(terminal).await;

        match result {
            Ok(outcome) => Ok(outcome),
            Err(StepError::Cancelled) => Ok(TurnOutcome::Cancelled),
            Err(StepError::Failed(error)) => Err(error),
        }
    }

    async fn run_inner(
        &self,
        session: &mut Session,
        events: &mpsc::Sender<AgentEvent>,
        cancellation: &CancellationToken,
    ) -> StepResult<TurnOutcome> {
        for _ in 0..self.max_iterations {
            if let Some(context_window) = self.context_window {
                let current_tokens = session.current_tokens();
                if compact::should_compact(current_tokens, context_window) {
                    let model = self.model();
                    match compact::compact_session(
                        self.provider.as_ref(),
                        &model,
                        session,
                        context_window,
                        cancellation,
                    )
                    .await
                    {
                        Ok(Some(stats)) => {
                            send_event(
                                events,
                                AgentEvent::Status(format!(
                                    "Compacted context: {} -> {} tokens ({} messages summarized)",
                                    stats.before_tokens,
                                    stats.after_tokens,
                                    stats.compacted_messages
                                )),
                                cancellation,
                            )
                            .await?;
                        }
                        Ok(None) => {}
                        Err(_) if cancellation.is_cancelled() => return Err(StepError::Cancelled),
                        Err(error) => {
                            let _ = send_event(
                                events,
                                AgentEvent::Status(format!("Auto-compaction skipped: {error:#}")),
                                cancellation,
                            )
                            .await;
                        }
                    }
                }
            }
            if let Some(budget) = self.history_budget {
                session.fit_history(budget);
            } else if let Some(context_window) = self.context_window {
                if session.current_tokens() >= context_window {
                    session.fit_history(context_window.saturating_mul(3));
                }
            }
            let reply = self.next_response(session, events, cancellation).await?;
            session.push_message(Message::Assistant {
                content: reply.content,
                reasoning_content: reply.reasoning,
                tool_calls: reply.calls.clone(),
            });
            flush_persistence_warning(session, events).await;
            if let Some((prompt_tokens, completion_tokens)) = reply.usage {
                session.record_usage(prompt_tokens, completion_tokens);
            }
            if reply.finish == FinishReason::Length {
                let warning = if reply.dropped_incomplete_calls {
                    "Response truncated mid-tool-call (reached model max output tokens)."
                } else {
                    "Response truncated (reached model max output tokens)."
                };
                send_event(events, AgentEvent::Status(warning.into()), cancellation).await?;
            }
            if reply.calls.is_empty() {
                return Ok(TurnOutcome::Completed);
            }
            for (index, call) in reply.calls.iter().enumerate() {
                if let Err(error) = self.execute_call(session, call, events, cancellation).await {
                    for skipped in &reply.calls[index + 1..] {
                        session.push_message(Message::Tool {
                            tool_call_id: skipped.id.clone(),
                            content: NOT_RUN.into(),
                        });
                    }
                    flush_persistence_warning(session, events).await;
                    return Err(error);
                }
            }
        }

        Err(StepError::Failed(AgentError::MaxIterations(
            self.max_iterations,
        )))
    }

    async fn next_response(
        &self,
        session: &Session,
        events: &mpsc::Sender<AgentEvent>,
        cancellation: &CancellationToken,
    ) -> StepResult<Reply> {
        let model = self.model();
        let messages = session.request_messages();
        let request = CompletionRequest {
            model: &model,
            messages: &messages,
            tools: session.tools.definitions(),
            stream: true,
        };
        let mut stream = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(StepError::Cancelled),
            response = self.provider.stream(request) => {
                response.map_err(|error| StepError::Failed(AgentError::Llm(format!("{error:#}"))))?
            }
        };

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut parts = BTreeMap::<usize, CallParts>::new();
        let mut usage = None;
        let mut finish = None;
        loop {
            let delta = tokio::select! {
                biased;
                _ = cancellation.cancelled() => return Err(StepError::Cancelled),
                next = stream.next() => next,
            };
            let Some(delta) = delta else { break };
            let delta =
                delta.map_err(|error| StepError::Failed(AgentError::Llm(format!("{error:#}"))))?;
            match delta {
                CompletionDelta::Finished(reason) if finish.is_none() => finish = Some(reason),
                CompletionDelta::AssistantText(text) if finish.is_none() => {
                    content.push_str(&text);
                    send_event(events, AgentEvent::AssistantDelta(text), cancellation).await?;
                }
                CompletionDelta::Reasoning(text) if finish.is_none() => {
                    reasoning.push_str(&text);
                    send_event(events, AgentEvent::ReasoningDelta(text), cancellation).await?;
                }
                CompletionDelta::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } if finish.is_none() => {
                    let call = parts.entry(index).or_default();
                    if let Some(id) = id {
                        call.id.push_str(&id);
                    }
                    if let Some(name) = name {
                        call.name.push_str(&name);
                    }
                    if let Some(arguments) = arguments {
                        call.arguments.push_str(&arguments);
                    }
                }
                CompletionDelta::Usage {
                    prompt_tokens,
                    completion_tokens,
                } if finish.is_none() => {
                    usage = Some((prompt_tokens, completion_tokens));
                }
                _ => {
                    return Err(StepError::Failed(AgentError::Llm(
                        "completion sent data after its finish event".into(),
                    )))
                }
            }
        }

        let finish = finish.ok_or_else(|| {
            StepError::Failed(AgentError::Llm(
                "completion ended without a finish event".into(),
            ))
        })?;
        if finish == FinishReason::ToolCalls && parts.is_empty() {
            return Err(StepError::Failed(AgentError::Llm(
                "completion indicated tool calls but sent none".into(),
            )));
        }
        // Some servers report `stop` alongside tool calls; the calls decide whether to continue.
        let mut ids = HashSet::new();
        let mut calls = Vec::with_capacity(parts.len());
        let mut dropped_incomplete_calls = false;
        for (expected_index, (index, call)) in parts.into_iter().enumerate() {
            if index != expected_index || call.id.trim().is_empty() || call.name.trim().is_empty() {
                if finish == FinishReason::Length {
                    dropped_incomplete_calls = true;
                    continue;
                }
                return Err(StepError::Failed(AgentError::Llm(
                    "incomplete or out-of-order tool call".into(),
                )));
            }
            if !ids.insert(call.id.clone()) {
                return Err(StepError::Failed(AgentError::Llm(
                    "duplicate tool call ID".into(),
                )));
            }
            calls.push(ToolCall::new(call.id, call.name, call.arguments));
        }
        Ok(Reply {
            content: (!content.is_empty()).then_some(content),
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            calls,
            usage,
            finish,
            dropped_incomplete_calls,
        })
    }

    async fn execute_call(
        &self,
        session: &mut Session,
        call: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
        cancellation: &CancellationToken,
    ) -> StepResult<()> {
        let (response, stop) = self.run_call(session, call, events, cancellation).await;
        let content = if response.is_error && !response.content.starts_with("Error: ") {
            format!("Error: {}", response.content)
        } else {
            response.content
        };
        // Record the result before anything can stop the turn, so history matches what ran.
        session.push_message(Message::Tool {
            tool_call_id: call.id.clone(),
            content: content.clone(),
        });
        flush_persistence_warning(session, events).await;
        if let Some(error) = stop {
            return Err(error);
        }
        send_event(
            events,
            AgentEvent::ToolFinished(ToolResult {
                call_id: call.id.clone(),
                content,
                is_error: response.is_error,
                diff: response.diff,
            }),
            cancellation,
        )
        .await
    }

    /// Returns the call's model-visible result, plus the error that ends the turn, if any.
    async fn run_call(
        &self,
        session: &mut Session,
        call: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
        cancellation: &CancellationToken,
    ) -> (ToolResponse, Option<StepError>) {
        if let Err(error) =
            send_event(events, AgentEvent::ToolStarted(call.clone()), cancellation).await
        {
            return (ToolResponse::error(NOT_RUN), Some(error));
        }
        let arguments = match serde_json::from_str::<Value>(&call.function.arguments) {
            Err(error) => {
                return (
                    ToolResponse::error(format!("invalid JSON tool arguments: {error}")),
                    None,
                )
            }
            Ok(arguments) if !arguments.is_object() => {
                return (
                    ToolResponse::error("tool arguments must be a JSON object"),
                    None,
                )
            }
            Ok(arguments) => arguments,
        };
        let Some(tool) = session.tools.get(&call.function.name).cloned() else {
            return (
                ToolResponse::error(format!("unknown tool: {}", call.function.name)),
                None,
            );
        };
        if self.confirm_precall && tool.requires_approval() {
            let pattern = precall_session_pattern(call, &arguments);
            if !session.is_approved(&pattern) {
                if let Some(approver) = self.approver.as_ref() {
                    let prompt = ApprovalPrompt {
                        call: call.clone(),
                        kind: ApprovalKind::PreCall,
                        summary: describe_call(call),
                        detail: arguments
                            .get("command")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        session_pattern: pattern.clone(),
                    };
                    let decision = tokio::select! {
                        biased;
                        _ = cancellation.cancelled() => {
                            return (ToolResponse::error(NOT_RUN), Some(StepError::Cancelled));
                        }
                        decision = approver.approve(&prompt) => decision,
                    };
                    match decision {
                        ApprovalDecision::AllowOnce => {}
                        ApprovalDecision::AllowForSession => session.allow_for_session(pattern),
                        ApprovalDecision::Deny => return (ToolResponse::error(DECLINED), None),
                    }
                }
            }
        }

        let (outcome, stop) =
            execute_tool_with_stream(&*tool, arguments.clone(), false, call, events, cancellation)
                .await;
        if let Some(stop) = stop {
            return (
                outcome.unwrap_or_else(|_| ToolResponse::error(INTERRUPTED)),
                Some(stop),
            );
        }
        match outcome {
            Ok(response) => (response, None),
            Err(ToolError::Recoverable(message)) => (ToolResponse::error(message), None),
            Err(ToolError::Fatal(error)) => {
                let message = format!("{error:#}");
                (
                    ToolResponse::error(message.clone()),
                    Some(StepError::Failed(AgentError::ToolRuntime(message))),
                )
            }
            Err(
                ref err @ (ToolError::SandboxDenied {
                    ref message,
                    ref summary,
                    ref session_pattern,
                }
                | ToolError::ApprovalRequired {
                    ref message,
                    ref summary,
                    ref session_pattern,
                    ..
                }),
            ) => {
                let (kind, detail) = match err {
                    ToolError::SandboxDenied { .. } => {
                        (ApprovalKind::SandboxEscalation, Some(summary.clone()))
                    }
                    ToolError::ApprovalRequired { detail, .. } => {
                        (ApprovalKind::OutsideWorkspace, detail.clone())
                    }
                    _ => unreachable!(),
                };
                let mut approved = session.is_approved(session_pattern);
                if !approved {
                    if let Some(approver) = self.approver.as_ref() {
                        let prompt = ApprovalPrompt {
                            call: call.clone(),
                            kind,
                            summary: summary.clone(),
                            detail,
                            session_pattern: session_pattern.clone(),
                        };
                        let decision = tokio::select! {
                            biased;
                            _ = cancellation.cancelled() => {
                                return (ToolResponse::error(NOT_RUN), Some(StepError::Cancelled));
                            }
                            decision = approver.approve(&prompt) => decision,
                        };
                        match decision {
                            ApprovalDecision::AllowOnce => approved = true,
                            ApprovalDecision::AllowForSession => {
                                session.allow_for_session(session_pattern.clone());
                                approved = true;
                            }
                            ApprovalDecision::Deny => {}
                        }
                    }
                }
                if !approved {
                    return (ToolResponse::error(message.clone()), None);
                }
                let (retry_outcome, stop) =
                    execute_tool_with_stream(&*tool, arguments, true, call, events, cancellation)
                        .await;
                if let Some(stop) = stop {
                    return (
                        retry_outcome.unwrap_or_else(|_| ToolResponse::error(INTERRUPTED)),
                        Some(stop),
                    );
                }
                match retry_outcome {
                    Ok(response) => (response, None),
                    Err(ToolError::Recoverable(msg))
                    | Err(ToolError::SandboxDenied { message: msg, .. })
                    | Err(ToolError::ApprovalRequired { message: msg, .. }) => {
                        (ToolResponse::error(msg), None)
                    }
                    Err(ToolError::Fatal(error)) => {
                        let msg = format!("{error:#}");
                        (
                            ToolResponse::error(msg.clone()),
                            Some(StepError::Failed(AgentError::ToolRuntime(msg))),
                        )
                    }
                }
            }
        }
    }
}

fn precall_session_pattern(call: &ToolCall, arguments: &Value) -> String {
    if let Some(command) = arguments.get("command").and_then(Value::as_str) {
        crate::tools::shell::shell_session_pattern(&call.function.name, command)
    } else {
        format!("tool:{}", call.function.name)
    }
}

async fn execute_tool_with_stream(
    tool: &dyn crate::tools::Tool,
    arguments: Value,
    escalated: bool,
    call: &ToolCall,
    events: &mpsc::Sender<AgentEvent>,
    cancellation: &CancellationToken,
) -> (Result<ToolResponse, ToolError>, Option<StepError>) {
    let (output, mut chunks) = mpsc::channel::<ToolOutput>(32);
    let mut context = ToolContext::new(cancellation.clone(), output);
    context.escalated = escalated;
    let execution = tool.execute(arguments, context);
    tokio::pin!(execution);
    let mut output_open = true;
    let outcome = loop {
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                return (Err(ToolError::Recoverable(INTERRUPTED.into())), Some(StepError::Cancelled));
            }
            next = chunks.recv(), if output_open => match next {
                Some(chunk) => {
                    if let Err(error) = emit_output(events, call, chunk, cancellation).await {
                        return (Err(ToolError::Recoverable(INTERRUPTED.into())), Some(error));
                    }
                }
                None => output_open = false,
            },
            result = &mut execution => break result,
        }
    };
    while let Ok(chunk) = chunks.try_recv() {
        if let Err(error) = emit_output(events, call, chunk, cancellation).await {
            return (outcome, Some(error));
        }
    }
    (outcome, None)
}

async fn emit_output(
    events: &mpsc::Sender<AgentEvent>,
    call: &ToolCall,
    output: ToolOutput,
    cancellation: &CancellationToken,
) -> StepResult<()> {
    send_event(
        events,
        AgentEvent::ToolOutput {
            call_id: call.id.clone(),
            stream: output.stream,
            chunk: output.chunk,
        },
        cancellation,
    )
    .await
}

async fn flush_persistence_warning(session: &mut Session, events: &mpsc::Sender<AgentEvent>) {
    if let Some(warning) = session.take_persistence_warning() {
        let _ = events.send(AgentEvent::Warning(warning)).await;
    }
}

async fn send_event(
    events: &mpsc::Sender<AgentEvent>,
    event: AgentEvent,
    cancellation: &CancellationToken,
) -> StepResult<()> {
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => Err(StepError::Cancelled),
        result = events.send(event) => result.map_err(|_| StepError::Failed(
            AgentError::Runtime("event receiver closed".into()),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use anyhow::anyhow;
    use async_trait::async_trait;
    use serde_json::{json, Value};
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::{
        Agent, ApprovalDecision, ApprovalKind, ApprovalPrompt, Approver, TurnOutcome, DECLINED,
        INTERRUPTED, NOT_RUN,
    };
    use crate::agent::events::{AgentError, AgentEvent};
    use crate::agent::session::Session;
    use crate::llm::{CompletionDelta, FinishReason, Message, ToolCall};
    use crate::test_support::{response, Script, ScriptedProvider};
    use crate::tools::{
        OutputStream, Tool, ToolContext, ToolDefinition, ToolError, ToolRegistry, ToolResponse,
    };

    #[derive(Clone, Copy)]
    enum ToolMode {
        Normal,
        Guarded,
        Recoverable,
        Fatal,
        Pending,
        CancelTurn,
    }

    struct MockTool {
        mode: ToolMode,
        calls: Mutex<Vec<Value>>,
    }

    impl MockTool {
        fn new(mode: ToolMode) -> Self {
            Self {
                mode,
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl Tool for MockTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new("mock", "A test tool", json!({"type": "object"}))
        }

        fn requires_approval(&self) -> bool {
            matches!(self.mode, ToolMode::Guarded)
        }

        async fn execute(
            &self,
            arguments: Value,
            context: ToolContext,
        ) -> Result<ToolResponse, ToolError> {
            self.calls.lock().unwrap().push(arguments.clone());
            match self.mode {
                ToolMode::Normal | ToolMode::Guarded => {
                    context
                        .emit(OutputStream::Stdout, "working")
                        .await
                        .map_err(ToolError::Fatal)?;
                    context
                        .emit(OutputStream::Stderr, "notice")
                        .await
                        .map_err(ToolError::Fatal)?;
                    Ok(ToolResponse::success(format!("processed {arguments}")))
                }
                ToolMode::Recoverable => Err(ToolError::Recoverable("try again".into())),
                ToolMode::Fatal => Err(ToolError::Fatal(anyhow!("process unavailable"))),
                ToolMode::Pending => {
                    context.cancellation.cancelled().await;
                    Err(ToolError::Fatal(anyhow!("cancelled")))
                }
                ToolMode::CancelTurn => {
                    context.cancellation.cancel();
                    Ok(ToolResponse::success("ran before cancel"))
                }
            }
        }
    }

    fn call_delta(
        index: usize,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) -> CompletionDelta {
        CompletionDelta::ToolCall {
            index,
            id: id.map(str::to_owned),
            name: name.map(str::to_owned),
            arguments: arguments.map(str::to_owned),
        }
    }

    fn registry(tool: Arc<MockTool>) -> ToolRegistry {
        let mut registry = ToolRegistry::default();
        registry.register(tool).expect("unique tool");
        registry
    }

    async fn run_scripted(
        provider: Arc<ScriptedProvider>,
        registry: ToolRegistry,
        max_iterations: usize,
    ) -> (Result<TurnOutcome, AgentError>, Vec<AgentEvent>, Session) {
        let agent = Agent::new(provider, "local", max_iterations);
        let mut session = Session::new("system", registry);
        let (outcome, events) = run_turn_collecting(&agent, &mut session, "fix the project").await;
        (outcome, events, session)
    }

    async fn run_turn_collecting(
        agent: &Agent,
        session: &mut Session,
        prompt: &str,
    ) -> (Result<TurnOutcome, AgentError>, Vec<AgentEvent>) {
        let (sender, mut receiver) = mpsc::channel(32);
        let collect = async {
            let mut events = Vec::new();
            while let Some(event) = receiver.recv().await {
                events.push(event);
            }
            events
        };
        tokio::join!(
            agent.run_turn(session, prompt, sender, CancellationToken::new()),
            collect,
        )
    }

    fn terminal_count(events: &[AgentEvent]) -> usize {
        events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    AgentEvent::Completed | AgentEvent::Cancelled | AgentEvent::Error(_)
                )
            })
            .count()
    }

    /// Gives scripted answers and records which calls it was asked about.
    struct ScriptedApprover {
        answers: Mutex<Vec<ApprovalDecision>>,
        asked: Mutex<Vec<String>>,
        kinds: Mutex<Vec<ApprovalKind>>,
    }

    #[async_trait]
    impl Approver for ScriptedApprover {
        async fn approve(&self, prompt: &ApprovalPrompt) -> ApprovalDecision {
            self.asked.lock().unwrap().push(prompt.call.id.clone());
            self.kinds.lock().unwrap().push(prompt.kind);
            self.answers.lock().unwrap().remove(0)
        }
    }

    #[tokio::test]
    async fn guarded_calls_run_only_when_approved() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                call_delta(0, Some("call-a"), Some("mock"), Some("{\"n\":1}")),
                call_delta(1, Some("call-b"), Some("mock"), Some("{\"n\":2}")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("done".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let approver = Arc::new(ScriptedApprover {
            answers: Mutex::new(vec![ApprovalDecision::Deny, ApprovalDecision::AllowOnce]),
            asked: Mutex::new(Vec::new()),
            kinds: Mutex::new(Vec::new()),
        });
        let tool = Arc::new(MockTool::new(ToolMode::Guarded));
        let agent = Agent::new(provider, "local", 3).with_approver(approver.clone());
        let mut session = Session::new("system", registry(tool.clone()));
        let (outcome, events) = run_turn_collecting(&agent, &mut session, "work").await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert_eq!(*approver.asked.lock().unwrap(), ["call-a", "call-b"]);
        assert_eq!(*tool.calls.lock().unwrap(), [json!({"n": 2})]);
        assert!(
            matches!(&session.history[3], Message::Tool { content, .. } if content == DECLINED)
        );
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::ToolFinished(result) if result.is_error && result.content == DECLINED
        )));
    }

    #[tokio::test]
    async fn requests_are_trimmed_to_the_history_budget() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("ok".into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]));
        let agent = Agent::new(provider.clone(), "local", 2).with_history_budget(400);
        let mut session = Session::new("system", ToolRegistry::default());
        session.history.extend([
            Message::User("old".into()),
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new("a".into(), "mock".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: "a".into(),
                content: "x".repeat(1000),
            },
            Message::Assistant {
                content: Some("done".into()),
                reasoning_content: None,
                tool_calls: vec![],
            },
        ]);
        let (outcome, _) = run_turn_collecting(&agent, &mut session, "new").await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests[0].messages.len(), 6);
        assert!(matches!(
            &requests[0].messages[3],
            Message::Tool { content, .. } if content.len() < 100
        ));
    }

    #[tokio::test]
    async fn streams_multiple_calls_in_order_and_records_valid_history() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                CompletionDelta::AssistantText("checking".into()),
                call_delta(1, Some("call-b"), Some("mock"), Some("{\"order\":")),
                call_delta(0, Some("call-a"), Some("mock"), Some("{\"order\":")),
                call_delta(0, None, None, Some("1}")),
                call_delta(1, None, None, Some("2}")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("done".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let tool = Arc::new(MockTool::new(ToolMode::Normal));
        let (outcome, events, session) =
            run_scripted(provider.clone(), registry(tool.clone()), 3).await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert_eq!(terminal_count(&events), 1);
        assert!(matches!(events.last(), Some(AgentEvent::Completed)));
        let started: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolStarted(call) => Some(call.id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(started, vec!["call-a", "call-b"]);
        let output: Vec<(&str, &OutputStream)> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolOutput {
                    call_id, stream, ..
                } => Some((call_id.as_str(), stream)),
                _ => None,
            })
            .collect();
        assert_eq!(
            output,
            vec![
                ("call-a", &OutputStream::Stdout),
                ("call-a", &OutputStream::Stderr),
                ("call-b", &OutputStream::Stdout),
                ("call-b", &OutputStream::Stderr),
            ]
        );
        assert_eq!(
            tool.calls.lock().unwrap().as_slice(),
            &[json!({"order": 1}), json!({"order": 2})]
        );
        assert!(
            matches!(&session.history[2], Message::Assistant { tool_calls, .. } if tool_calls.len() == 2)
        );
        assert!(
            matches!(&session.history[3], Message::Tool { tool_call_id, .. } if tool_call_id == "call-a")
        );
        assert!(
            matches!(&session.history[4], Message::Tool { tool_call_id, .. } if tool_call_id == "call-b")
        );
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].messages, session.history[..5]);
        assert_eq!(requests[1].tools.len(), 1);
    }

    #[tokio::test]
    async fn invalid_arguments_and_recoverable_tool_errors_reach_the_model() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                call_delta(0, Some("bad-json"), Some("mock"), Some("{")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                call_delta(0, Some("tool-error"), Some("mock"), Some("{}")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("recovered".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let tool = Arc::new(MockTool::new(ToolMode::Recoverable));
        let (outcome, events, session) = run_scripted(provider, registry(tool.clone()), 4).await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert_eq!(tool.calls.lock().unwrap().len(), 1);
        let failed: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolFinished(result) if result.is_error => {
                    Some(result.call_id.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(failed, vec!["bad-json", "tool-error"]);
        assert!(
            matches!(&session.history[3], Message::Tool { content, .. } if content.starts_with("Error: invalid JSON"))
        );
        assert!(
            matches!(&session.history[5], Message::Tool { content, .. } if content == "Error: try again")
        );
        assert_eq!(terminal_count(&events), 1);
    }

    #[tokio::test]
    async fn stop_finish_reason_with_tool_calls_still_runs_them() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                call_delta(0, Some("labelled-stop"), Some("mock"), Some("{}")),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            response(vec![
                CompletionDelta::AssistantText("done".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let tool = Arc::new(MockTool::new(ToolMode::Normal));
        let (outcome, events, session) = run_scripted(provider, registry(tool.clone()), 3).await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert_eq!(tool.calls.lock().unwrap().len(), 1);
        assert!(
            matches!(&session.history[3], Message::Tool { tool_call_id, .. } if tool_call_id == "labelled-stop")
        );
        assert_eq!(terminal_count(&events), 1);
    }

    #[tokio::test]
    async fn provider_errors_keep_their_cause() {
        let provider = Arc::new(ScriptedProvider::new(vec![Script::Fail]));
        let (outcome, _, _) = run_scripted(provider, ToolRegistry::default(), 1).await;
        assert!(
            matches!(&outcome, Err(AgentError::Llm(message)) if message == "provider unavailable: connection refused"),
            "{outcome:?}"
        );
    }

    #[tokio::test]
    async fn a_turn_after_an_unanswered_turn_keeps_roles_alternating() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            Script::Fail,
            response(vec![
                CompletionDelta::AssistantText("answer".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Agent::new(provider.clone(), "local", 2);
        let mut session = Session::new("system", ToolRegistry::default());
        for prompt in ["first", "second"] {
            let _ = run_turn_collecting(&agent, &mut session, prompt).await;
        }
        let requests = provider.requests.lock().unwrap();
        let roles: Vec<_> = requests[1]
            .messages
            .iter()
            .map(|message| match message {
                Message::System { .. } => "system",
                Message::User(_) => "user",
                Message::Assistant { .. } => "assistant",
                Message::Tool { .. } => "tool",
            })
            .collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
        assert_eq!(session.history.len(), 5);
    }

    #[tokio::test]
    async fn reasoning_streams_and_is_replayed_only_within_its_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                CompletionDelta::Reasoning("plan the call".into()),
                call_delta(0, Some("call-a"), Some("mock"), Some("{}")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("done".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            response(vec![
                CompletionDelta::AssistantText("again".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Agent::new(provider.clone(), "local", 3);
        let mut session = Session::new(
            "system",
            registry(Arc::new(MockTool::new(ToolMode::Normal))),
        );
        let (outcome, events) = run_turn_collecting(&agent, &mut session, "first").await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert_eq!(
            events[0],
            AgentEvent::ReasoningDelta("plan the call".into())
        );
        let (outcome, _) = run_turn_collecting(&agent, &mut session, "second").await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);

        let reasoning = |message: &Message| match message {
            Message::Assistant {
                reasoning_content, ..
            } => reasoning_content.clone(),
            _ => None,
        };
        let requests = provider.requests.lock().unwrap();
        assert_eq!(
            reasoning(&requests[1].messages[2]).as_deref(),
            Some("plan the call")
        );
        assert_eq!(reasoning(&requests[2].messages[2]), None);
    }

    #[tokio::test]
    async fn calls_that_already_ran_keep_their_results_when_the_turn_is_cancelled() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            call_delta(0, Some("first"), Some("mock"), Some("{}")),
            call_delta(1, Some("second"), Some("mock"), Some("{}")),
            CompletionDelta::Finished(FinishReason::ToolCalls),
        ])]));
        let tool = Arc::new(MockTool::new(ToolMode::CancelTurn));
        let (outcome, events, session) = run_scripted(provider, registry(tool.clone()), 2).await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Cancelled);
        assert_eq!(tool.calls.lock().unwrap().len(), 1);
        assert_eq!(
            &session.history[3..],
            &[
                Message::Tool {
                    tool_call_id: "first".into(),
                    content: "ran before cancel".into()
                },
                Message::Tool {
                    tool_call_id: "second".into(),
                    content: NOT_RUN.into()
                },
            ]
        );
        assert!(matches!(events.last(), Some(AgentEvent::Cancelled)));
        assert_eq!(terminal_count(&events), 1);
    }

    #[tokio::test]
    async fn reports_provider_failures_and_incomplete_streams_without_partial_history() {
        for script in [
            Script::Fail,
            Script::Deltas(vec![
                Ok(CompletionDelta::AssistantText("partial".into())),
                Err(anyhow!("broken stream")),
            ]),
            response(vec![CompletionDelta::AssistantText("partial".into())]),
        ] {
            let provider = Arc::new(ScriptedProvider::new(vec![script]));
            let (outcome, events, session) =
                run_scripted(provider, ToolRegistry::default(), 2).await;
            assert!(matches!(outcome, Err(AgentError::Llm(_))));
            assert_eq!(session.history.len(), 2);
            assert_eq!(terminal_count(&events), 1);
            assert!(matches!(
                events.last(),
                Some(AgentEvent::Error(AgentError::Llm(_)))
            ));
        }
    }

    #[tokio::test]
    async fn cancels_partial_stream_without_committing_an_assistant_message() {
        let provider = Arc::new(ScriptedProvider::new(vec![Script::TextThenPending]));
        let agent = Agent::new(provider, "local", 2);
        let mut session = Session::new("system", ToolRegistry::default());
        let cancellation = CancellationToken::new();
        let (sender, mut receiver) = mpsc::channel(32);
        let observe = async {
            assert!(matches!(
                receiver.recv().await,
                Some(AgentEvent::AssistantDelta(_))
            ));
            cancellation.cancel();
            let mut rest = Vec::new();
            while let Some(event) = receiver.recv().await {
                rest.push(event);
            }
            rest
        };
        let (outcome, rest) = tokio::join!(
            agent.run_turn(&mut session, "task", sender, cancellation.clone()),
            observe,
        );
        assert_eq!(outcome.unwrap(), TurnOutcome::Cancelled);
        assert!(matches!(rest.as_slice(), [AgentEvent::Cancelled]));
        assert_eq!(session.history.len(), 2);
    }

    #[tokio::test]
    async fn cancelling_an_active_tool_records_an_interrupted_result() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            call_delta(0, Some("pending"), Some("mock"), Some("{}")),
            CompletionDelta::Finished(FinishReason::ToolCalls),
        ])]));
        let agent = Agent::new(provider, "local", 2);
        let mut session = Session::new(
            "system",
            registry(Arc::new(MockTool::new(ToolMode::Pending))),
        );
        let cancellation = CancellationToken::new();
        let (sender, mut receiver) = mpsc::channel(32);
        let observe = async {
            assert!(matches!(
                receiver.recv().await,
                Some(AgentEvent::ToolStarted(_))
            ));
            cancellation.cancel();
            receiver.recv().await
        };
        let (outcome, terminal) = tokio::join!(
            agent.run_turn(&mut session, "task", sender, cancellation.clone()),
            observe,
        );
        assert_eq!(outcome.unwrap(), TurnOutcome::Cancelled);
        assert!(matches!(terminal, Some(AgentEvent::Cancelled)));
        assert_eq!(session.history.len(), 4);
        assert_eq!(
            session.history[3],
            Message::Tool {
                tool_call_id: "pending".into(),
                content: INTERRUPTED.into()
            }
        );
    }

    #[tokio::test]
    async fn fatal_tool_errors_are_recorded_before_the_turn_stops() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            call_delta(0, Some("fatal"), Some("mock"), Some("{}")),
            CompletionDelta::Finished(FinishReason::ToolCalls),
        ])]));
        let (outcome, events, session) = run_scripted(
            provider,
            registry(Arc::new(MockTool::new(ToolMode::Fatal))),
            2,
        )
        .await;
        assert!(
            matches!(&outcome, Err(AgentError::ToolRuntime(message)) if message == "process unavailable")
        );
        assert_eq!(session.history.len(), 4);
        assert!(
            matches!(&session.history[3], Message::Tool { tool_call_id, content } if tool_call_id == "fatal" && content == "Error: process unavailable")
        );
        assert_eq!(terminal_count(&events), 1);
    }

    #[tokio::test]
    async fn stops_at_the_iteration_limit_with_complete_tool_results() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            call_delta(0, Some("first"), Some("mock"), Some("{}")),
            CompletionDelta::Finished(FinishReason::ToolCalls),
        ])]));
        let (outcome, events, session) = run_scripted(
            provider,
            registry(Arc::new(MockTool::new(ToolMode::Normal))),
            1,
        )
        .await;
        assert_eq!(outcome.unwrap_err(), AgentError::MaxIterations(1));
        assert_eq!(session.history.len(), 4);
        assert!(matches!(
            events.last(),
            Some(AgentEvent::Error(AgentError::MaxIterations(1)))
        ));
        assert_eq!(terminal_count(&events), 1);
    }

    struct EscalatingTool {
        attempts: Mutex<Vec<bool>>,
    }

    #[async_trait]
    impl Tool for EscalatingTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new("esc", "Escalating tool", json!({"type": "object"}))
        }

        async fn execute(
            &self,
            _arguments: Value,
            context: ToolContext,
        ) -> Result<ToolResponse, ToolError> {
            self.attempts.lock().unwrap().push(context.escalated);
            if !context.escalated {
                Err(ToolError::SandboxDenied {
                    message: "exit code: 1\nOperation not permitted".into(),
                    summary: "curl https://example.com".into(),
                    session_pattern: "sandbox:curl".into(),
                })
            } else {
                Ok(ToolResponse::success("escalated ok"))
            }
        }
    }

    #[tokio::test]
    async fn post_failure_sandbox_escalation_and_session_approval_cache_work() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            response(vec![
                call_delta(0, Some("c1"), Some("esc"), Some("{}")),
                call_delta(1, Some("c2"), Some("esc"), Some("{}")),
                CompletionDelta::Finished(FinishReason::ToolCalls),
            ]),
            response(vec![
                CompletionDelta::AssistantText("done".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let approver = Arc::new(ScriptedApprover {
            answers: Mutex::new(vec![ApprovalDecision::AllowForSession]),
            asked: Mutex::new(Vec::new()),
            kinds: Mutex::new(Vec::new()),
        });
        let tool = Arc::new(EscalatingTool {
            attempts: Mutex::new(Vec::new()),
        });
        let mut tools = ToolRegistry::default();
        tools.register(tool.clone()).unwrap();
        let agent = Agent::new(provider, "local", 4)
            .with_approver(approver.clone())
            .with_precall_confirmation(false);
        let mut session = Session::new("sys", tools);

        let (outcome, _) = run_turn_collecting(&agent, &mut session, "fetch").await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        // First call prompted and retried escalated; second call reused the session grant!
        assert_eq!(*approver.asked.lock().unwrap(), ["c1"]);
        assert_eq!(
            *approver.kinds.lock().unwrap(),
            [ApprovalKind::SandboxEscalation]
        );
        assert_eq!(*tool.attempts.lock().unwrap(), [false, true, false, true]);
    }

    #[tokio::test]
    async fn auto_compacts_at_85_percent_of_16k_context_window_while_keeping_jsonl_full() {
        let temp = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");

        let big_payload = "x".repeat(20_000); // ~5715 tokens per message
        let provider = Arc::new(ScriptedProvider::new(vec![
            // Turn 1
            response(vec![
                CompletionDelta::AssistantText(big_payload.clone()),
                CompletionDelta::Usage {
                    prompt_tokens: 1_000,
                    completion_tokens: Some(5_700),
                },
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            // Turn 2
            response(vec![
                CompletionDelta::AssistantText(big_payload.clone()),
                CompletionDelta::Usage {
                    prompt_tokens: 8_000,
                    completion_tokens: Some(5_700),
                },
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            // Turn 3 triggers compaction (>= 85% of 16,000 = 13,600):
            // 1) Compaction summarization call
            response(vec![
                CompletionDelta::AssistantText(
                    "1. Primary Goal\nWork\n2. Technical Constraints\nNone\n3. Completed Changes & Files Modified\nA\n4. Current State / Failing Tests\nOK\n5. Immediate Next Step\nContinue".into(),
                ),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            // 2) Turn 3 actual response
            response(vec![
                CompletionDelta::AssistantText("final answer".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));

        let agent = Agent::new(provider.clone(), "local", 4).with_context_window(16_000);
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir,
            Some(temp.0.clone()),
            Some("local".into()),
        );

        let (o1, _) = run_turn_collecting(&agent, &mut session, "turn 1").await;
        assert_eq!(o1.unwrap(), TurnOutcome::Completed);
        let (o2, _) = run_turn_collecting(&agent, &mut session, "turn 2").await;
        assert_eq!(o2.unwrap(), TurnOutcome::Completed);
        let (o3, events3) = run_turn_collecting(&agent, &mut session, "turn 3").await;
        assert_eq!(o3.unwrap(), TurnOutcome::Completed);

        assert!(events3
            .iter()
            .any(|e| matches!(e, AgentEvent::Status(s) if s.contains("Compacted context"))));
        assert!(session.history.iter().any(
            |m| matches!(m, Message::User(prompt) if prompt.content.contains("<compacted_history>"))
        ));

        let log_path = session.log_path().unwrap();
        let log_contents = std::fs::read_to_string(log_path).unwrap();
        assert!(log_contents.contains("turn 1"));
        assert!(log_contents.contains("turn 2"));
        assert!(log_contents.contains("turn 3"));
        assert!(!log_contents.contains("<compacted_history>"));
    }

    #[tokio::test]
    async fn length_finish_reason_completes_gracefully_with_status_warning() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("partial output".into()),
            CompletionDelta::Finished(FinishReason::Length),
        ])]));
        let (outcome, events, session) = run_scripted(provider, ToolRegistry::default(), 2).await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Status(msg) if msg.contains("Response truncated")
        )));
        assert!(matches!(
            session.history.last(),
            Some(Message::Assistant { content: Some(text), tool_calls, .. })
                if text == "partial output" && tool_calls.is_empty()
        ));
    }

    #[tokio::test]
    async fn length_finish_reason_drops_incomplete_tool_call_without_crashing() {
        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("working".into()),
            call_delta(0, None, Some("mock"), Some("{\"partial")),
            CompletionDelta::Finished(FinishReason::Length),
        ])]));
        let tool = Arc::new(MockTool::new(ToolMode::Normal));
        let (outcome, events, session) = run_scripted(provider, registry(tool.clone()), 2).await;

        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        assert!(tool.calls.lock().unwrap().is_empty());
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Status(msg) if msg.contains("mid-tool-call")
        )));
        assert!(matches!(
            session.history.last(),
            Some(Message::Assistant { content: Some(text), tool_calls, .. })
                if text == "working" && tool_calls.is_empty()
        ));
    }

    #[tokio::test]
    async fn run_turn_emits_warning_once_when_persistence_fails() {
        let temp = crate::test_support::TempWorkspace::new();
        let blocked_dir = temp.0.join("not-a-dir");
        std::fs::write(&blocked_dir, "blocker").unwrap();

        let provider = Arc::new(ScriptedProvider::new(vec![response(vec![
            CompletionDelta::AssistantText("still answered".into()),
            CompletionDelta::Finished(FinishReason::Stop),
        ])]));
        let agent = Agent::new(provider, "local", 2);
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            blocked_dir,
            Some(temp.0.clone()),
            Some("local".into()),
        );

        let (outcome, events) = run_turn_collecting(&agent, &mut session, "hello").await;
        assert_eq!(outcome.unwrap(), TurnOutcome::Completed);
        let warnings: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Warning(msg) => Some(msg.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("Session persistence failed"));
        assert!(session.log_path().is_none());
        assert_eq!(session.history.len(), 3);
        assert!(matches!(
            session.history.last(),
            Some(Message::Assistant { content: Some(text), .. }) if text == "still answered"
        ));
    }
}
