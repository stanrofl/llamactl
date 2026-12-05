pub mod app;
pub mod ui;

use std::io::{self, Stdout};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use crossterm::cursor::Show;
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::{Stream, StreamExt};
use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::Terminal;
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;

use self::app::{Action, App, EntryKind};
use crate::agent::compact;
use crate::agent::events::{AgentError, AgentEvent};
use crate::agent::runtime::{Agent, ApprovalDecision, ApprovalPrompt, Approver, TurnOutcome};
use crate::agent::session::Session;
use crate::config::SandboxMode;
use crate::tools::shell::Shell;

// Keys arriving this soon after Enter are a paste, so Enter becomes a newline.
const PASTE_WINDOW: Duration = Duration::from_millis(15);

struct TerminalGuard(Terminal<CrosstermBackend<Stdout>>);

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("cannot enable terminal raw mode")?;
        if let Err(error) = execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture) {
            let _ = disable_raw_mode();
            return Err(error).context("cannot enter alternate screen");
        }
        // Windows consoles deliver pastes as key events instead.
        #[cfg(not(windows))]
        let _ = execute!(io::stdout(), crossterm::event::EnableBracketedPaste);
        match Terminal::new(CrosstermBackend::new(io::stdout())) {
            Ok(terminal) => Ok(Self(terminal)),
            Err(error) => {
                restore_terminal();
                Err(error).context("cannot initialize terminal")
            }
        }
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    #[cfg(not(windows))]
    let _ = execute!(io::stdout(), crossterm::event::DisableBracketedPaste);
    let _ = execute!(
        io::stdout(),
        DisableMouseCapture,
        LeaveAlternateScreen,
        Show
    );
}

type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;

/// Restores the terminal before a UI-thread panic message prints, so it stays visible.
struct PanicRestore(Arc<PanicHook>);

impl PanicRestore {
    fn install() -> Self {
        let previous: Arc<PanicHook> = Arc::new(std::panic::take_hook());
        let ui_thread = std::thread::current().id();
        let chained = previous.clone();
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().id() == ui_thread {
                restore_terminal();
            }
            chained(info);
        }));
        Self(previous)
    }
}

impl Drop for PanicRestore {
    fn drop(&mut self) {
        // The hook cannot be replaced while this thread is panicking.
        if !std::thread::panicking() {
            let previous = self.0.clone();
            std::panic::set_hook(Box::new(move |info| previous(info)));
        }
    }
}

pub async fn run(
    agent: Agent,
    session: Session,
    model: String,
    shell_name: String,
    shell: Arc<Shell>,
    confirm: bool,
) -> Result<()> {
    let (approver, approvals) = mpsc::unbounded_channel();
    let agent = agent
        .with_approver(Arc::new(ChannelApprover(approver)))
        .with_precall_confirmation(confirm);
    let mut terminal = TerminalGuard::enter()?;
    let _panic_restore = PanicRestore::install();
    let mut input = EventStream::new();
    drive(
        &mut terminal.0,
        &mut input,
        Arc::new(agent),
        Arc::new(Mutex::new(session)),
        approvals,
        model,
        shell_name,
        Some(shell),
    )
    .await
    .map(|_| ())
}

type ApprovalRequest = (ApprovalPrompt, oneshot::Sender<ApprovalDecision>);

/// Forwards approval requests to the UI and waits for the user's answer.
struct ChannelApprover(mpsc::UnboundedSender<ApprovalRequest>);

#[async_trait]
impl Approver for ChannelApprover {
    async fn approve(&self, prompt: &ApprovalPrompt) -> ApprovalDecision {
        let (answer, reply) = oneshot::channel();
        if self.0.send((prompt.clone(), answer)).is_ok() {
            reply.await.unwrap_or(ApprovalDecision::Deny)
        } else {
            ApprovalDecision::Deny
        }
    }
}

type Turn = (
    CancellationToken,
    JoinHandle<Result<TurnOutcome, AgentError>>,
);

enum SubmitOutcome {
    None,
    Turn(Turn),
    Quit,
}

#[allow(clippy::too_many_arguments)]
async fn drive<B, S>(
    terminal: &mut Terminal<B>,
    input: &mut S,
    agent: Arc<Agent>,
    session: Arc<Mutex<Session>>,
    mut approvals: mpsc::UnboundedReceiver<ApprovalRequest>,
    model: String,
    shell_name: String,
    shell: Option<Arc<Shell>>,
) -> Result<App>
where
    B: Backend,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    let sandbox_mode = shell
        .as_ref()
        .map_or(SandboxMode::WorkspaceWrite, |s| s.sandbox_mode());
    let mut app = App::new(model, shell_name).with_sandbox_mode(sandbox_mode);
    {
        let locked = session.lock().await;
        if !locked.history.is_empty() {
            app.load_history(&locked.history);
        }
    }
    let (sender, mut events) = mpsc::channel::<AgentEvent>(64);
    let mut turn: Option<Turn> = None;
    let mut approval: Option<oneshot::Sender<ApprovalDecision>> = None;
    let mut ticker = tokio::time::interval(Duration::from_millis(33));
    ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let paste_window = tokio::time::sleep(Duration::ZERO);
    tokio::pin!(paste_window);
    let mut pending_submit = false;
    terminal.draw(|frame| ui::draw(frame, &mut app))?;
    let mut dirty = false;

    let outcome = loop {
        tokio::select! {
            // Input first, so keys queued behind Enter are seen before the paste window closes.
            biased;
            next = input.next() => match next {
                Some(Ok(Event::Key(key))) if key.kind != KeyEventKind::Release => {
                    if std::mem::take(&mut pending_submit) {
                        if continues_paste(&key) {
                            app.paste("\n");
                        } else {
                            match submit(&mut app, &agent, &session, &sender, shell.as_deref()).await {
                                SubmitOutcome::Turn(t) => turn = Some(t),
                                SubmitOutcome::Quit => break Ok(()),
                                SubmitOutcome::None => {}
                            }
                        }
                    }
                    match app.key(key) {
                        Action::None => {}
                        Action::Quit => break Ok(()),
                        Action::Cancel => {
                            if let Some((token, _)) = &turn {
                                if !token.is_cancelled() {
                                    token.cancel();
                                    app.push(EntryKind::Status, "Cancelling turn...".into());
                                }
                            }
                        }
                        Action::Submit => {
                            pending_submit = true;
                            paste_window
                                .as_mut()
                                .reset(tokio::time::Instant::now() + PASTE_WINDOW);
                        }
                        Action::Answer(decision) => {
                            if let Some(answer) = approval.take() {
                                let _ = answer.send(decision);
                            }
                        }
                    }
                    dirty = true;
                }
                Some(Ok(Event::Paste(text))) => {
                    if std::mem::take(&mut pending_submit) {
                        app.paste("\n");
                    }
                    app.paste(&text);
                    dirty = true;
                }
                Some(Ok(Event::Mouse(mouse))) => {
                    match mouse.kind {
                        MouseEventKind::ScrollUp => {
                            app.scroll_up(3);
                            dirty = true;
                        }
                        MouseEventKind::ScrollDown => {
                            app.scroll_down(3);
                            dirty = true;
                        }
                        _ => {}
                    }
                }
                Some(Ok(Event::Resize(_, _))) => {
                    if let Err(error) = terminal.autoresize() {
                        break Err(error.into());
                    }
                    dirty = true;
                }
                Some(Ok(_)) => {}
                Some(Err(error)) => break Err(error.into()),
                None => break Err(anyhow::anyhow!("terminal input closed")),
            },
            () = &mut paste_window, if pending_submit => {
                pending_submit = false;
                match submit(&mut app, &agent, &session, &sender, shell.as_deref()).await {
                    SubmitOutcome::Turn(t) => turn = Some(t),
                    SubmitOutcome::Quit => break Ok(()),
                    SubmitOutcome::None => {}
                }
                dirty = true;
            }
            _ = ticker.tick() => {
                if turn.as_ref().is_some_and(|(_, handle)| handle.is_finished()) {
                    if let Some((_, handle)) = turn.take() {
                        if let Err(error) = handle.await {
                            app.apply(AgentEvent::Error(AgentError::Runtime(format!("agent task failed: {error}"))));
                            dirty = true;
                        }
                    }
                }
                if dirty {
                    if let Err(error) = terminal.draw(|frame| ui::draw(frame, &mut app)) {
                        break Err(error.into());
                    }
                    dirty = false;
                }
            }
            Some(event) = events.recv() => {
                let finished = matches!(event, AgentEvent::Completed | AgentEvent::Cancelled | AgentEvent::Error(_));
                app.apply(event);
                if finished {
                    approval = None;
                    if let Some((_, handle)) = turn.take() {
                        if let Err(error) = handle.await {
                            app.push(EntryKind::Error, format!("agent task failed: {error}"));
                        }
                    }
                }
                dirty = true;
            }
            // After events, so the call being approved is already on screen.
            Some((prompt, answer)) = approvals.recv(), if approval.is_none() => {
                app.request_approval(prompt);
                approval = Some(answer);
                dirty = true;
            }
        }
    };
    if let Some((token, handle)) = turn {
        token.cancel();
        let _ = handle.await;
    }
    outcome?;
    Ok(app)
}

fn continues_paste(key: &KeyEvent) -> bool {
    match key.code {
        KeyCode::Enter | KeyCode::Tab => true,
        KeyCode::Char(_) => {
            !key.modifiers.contains(KeyModifiers::CONTROL)
                || key.modifiers.contains(KeyModifiers::ALT)
        }
        _ => false,
    }
}

/// Starts a turn with the pending input, or handles slash commands.
async fn submit(
    app: &mut App,
    agent: &Arc<Agent>,
    session: &Arc<Mutex<Session>>,
    sender: &mpsc::Sender<AgentEvent>,
    shell: Option<&Shell>,
) -> SubmitOutcome {
    let prompt = app.take_input();
    let trimmed = prompt.trim();
    if trimmed == "/clear" {
        session.lock().await.clear();
        app.clear();
        return SubmitOutcome::None;
    }
    if trimmed == "/quit" {
        return SubmitOutcome::Quit;
    }
    if trimmed == "/compact" {
        let context_window = agent.context_window().unwrap_or(128_000);
        let model = agent.model();
        let mut locked = session.lock().await;
        let cancel = CancellationToken::new();
        match compact::compact_session(
            agent.provider().as_ref(),
            &model,
            &mut locked,
            context_window,
            &cancel,
        )
        .await
        {
            Ok(Some(stats)) => app.push(
                EntryKind::Status,
                format!(
                    "Compacted context: {} -> {} tokens ({} messages summarized)",
                    stats.before_tokens, stats.after_tokens, stats.compacted_messages
                ),
            ),
            Ok(None) => app.push(EntryKind::Status, "Nothing to compact".to_owned()),
            Err(error) => app.push(EntryKind::Error, format!("Compaction failed: {error:#}")),
        }
        return SubmitOutcome::None;
    }
    if let Some(rest) = trimmed.strip_prefix("/model") {
        let arg = rest.trim();
        if arg.is_empty() {
            app.push(
                EntryKind::Status,
                format!("Current model: {}", agent.model()),
            );
        } else {
            agent.set_model(arg);
            app.model = arg.to_owned();
            app.push(EntryKind::Status, format!("Model switched to {arg}"));
        }
        return SubmitOutcome::None;
    }
    if let Some(rest) = trimmed.strip_prefix("/sandbox") {
        let arg = rest.trim();
        if arg.is_empty() {
            app.push(
                EntryKind::Status,
                format!("Current sandbox mode: {}", app.sandbox_mode.as_str()),
            );
        } else {
            match SandboxMode::parse(arg) {
                Ok(mode) => {
                    if let Some(shell) = shell {
                        shell.set_sandbox_mode(mode).await;
                    }
                    app.sandbox_mode = mode;
                    app.push(
                        EntryKind::Status,
                        format!("Sandbox mode set to {}", mode.as_str()),
                    );
                }
                Err(error) => app.push(EntryKind::Error, error.to_string()),
            }
        }
        return SubmitOutcome::None;
    }

    app.begin_turn(prompt.clone());
    let token = CancellationToken::new();
    let handle = tokio::spawn({
        let agent = agent.clone();
        let session = session.clone();
        let sender = sender.clone();
        let cancellation = token.clone();
        async move {
            let mut session = session.lock().await;
            agent
                .run_turn(&mut session, prompt, sender, cancellation)
                .await
        }
    });
    SubmitOutcome::Turn((token, handle))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use futures_util::{stream, StreamExt};
    use ratatui::backend::TestBackend;
    use serde_json::{json, Value};

    use super::*;
    use crate::llm::{
        CompletionDelta, CompletionRequest, CompletionStream, FinishReason, LlmProvider, Message,
    };
    use crate::tools::{
        OutputStream, Tool, ToolContext, ToolDefinition, ToolError, ToolRegistry, ToolResponse,
    };

    struct UnexpectedProvider;

    struct TwoTurns {
        calls: AtomicUsize,
        started: mpsc::UnboundedSender<usize>,
    }

    struct PendingTurn {
        started: mpsc::UnboundedSender<()>,
    }

    struct ToolTurn {
        requests: AtomicUsize,
        started: mpsc::UnboundedSender<()>,
    }

    #[async_trait]
    impl LlmProvider for ToolTurn {
        async fn stream(&self, _request: CompletionRequest<'_>) -> Result<CompletionStream> {
            let number = self.requests.fetch_add(1, Ordering::SeqCst);
            if number == 0 {
                self.started.send(()).unwrap();
                Ok(stream::iter(
                    [
                        CompletionDelta::ToolCall {
                            index: 0,
                            id: Some("call-1".into()),
                            name: Some("mock".into()),
                            arguments: Some("{}".into()),
                        },
                        CompletionDelta::Finished(FinishReason::ToolCalls),
                    ]
                    .into_iter()
                    .map(Ok),
                )
                .boxed())
            } else {
                Ok(stream::iter(
                    [
                        CompletionDelta::AssistantText("inspected".into()),
                        CompletionDelta::Finished(FinishReason::Stop),
                    ]
                    .into_iter()
                    .map(Ok),
                )
                .boxed())
            }
        }
    }

    struct StreamingTool;

    #[async_trait]
    impl Tool for StreamingTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new("mock", "Inspect", json!({"type":"object"}))
        }

        async fn execute(&self, _: Value, context: ToolContext) -> Result<ToolResponse, ToolError> {
            context
                .emit(OutputStream::Stdout, "checking\n")
                .await
                .map_err(ToolError::Fatal)?;
            context
                .emit(OutputStream::Stderr, "notice\n")
                .await
                .map_err(ToolError::Fatal)?;
            Ok(ToolResponse::success("checked"))
        }
    }

    #[async_trait]
    impl LlmProvider for PendingTurn {
        async fn stream(&self, _request: CompletionRequest<'_>) -> Result<CompletionStream> {
            self.started.send(()).unwrap();
            Ok(stream::pending().boxed())
        }
    }

    #[async_trait]
    impl LlmProvider for TwoTurns {
        async fn stream(&self, request: CompletionRequest<'_>) -> Result<CompletionStream> {
            let number = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            assert_eq!(request.messages.len(), number * 2 - 1);
            self.started.send(number).unwrap();
            Ok(stream::iter([
                Ok(CompletionDelta::AssistantText(format!("reply {number}"))),
                Ok(CompletionDelta::Finished(FinishReason::Stop)),
            ])
            .boxed())
        }
    }

    fn send_key(sender: &mpsc::UnboundedSender<io::Result<Event>>, code: KeyCode) {
        sender
            .send(Ok(Event::Key(KeyEvent::new(code, KeyModifiers::NONE))))
            .unwrap();
    }

    fn submit(sender: &mpsc::UnboundedSender<io::Result<Event>>, text: &str) {
        for character in text.chars() {
            send_key(sender, KeyCode::Char(character));
        }
        send_key(sender, KeyCode::Enter);
    }

    #[async_trait]
    impl LlmProvider for UnexpectedProvider {
        async fn stream(&self, _request: CompletionRequest<'_>) -> Result<CompletionStream> {
            anyhow::bail!("provider should not be called without a task")
        }
    }

    fn idle_agent() -> (Arc<Agent>, Arc<Mutex<Session>>) {
        (
            Arc::new(Agent::new(Arc::new(UnexpectedProvider), "local", 3)),
            Arc::new(Mutex::new(Session::new("", ToolRegistry::default()))),
        )
    }

    #[tokio::test]
    async fn idle_escape_exits_without_starting_an_agent_turn() {
        let (agent, session) = idle_agent();
        let mut terminal = Terminal::new(TestBackend::new(60, 14)).unwrap();
        let input = stream::iter([Ok(Event::Key(KeyEvent::new(
            KeyCode::Esc,
            KeyModifiers::NONE,
        )))]);
        let app = drive(
            &mut terminal,
            &mut Box::pin(input),
            agent,
            session.clone(),
            no_approvals(),
            "local".into(),
            "pwsh".into(),
            None,
        )
        .await
        .unwrap();
        assert!(!app.active);
        assert!(session.lock().await.history.is_empty());
    }

    #[tokio::test]
    async fn terminal_input_failure_exits_without_losing_the_error() {
        let (agent, session) = idle_agent();
        let mut terminal = Terminal::new(TestBackend::new(60, 14)).unwrap();
        let input = stream::iter([Err(io::Error::other("input unavailable"))]);
        let error = drive(
            &mut terminal,
            &mut Box::pin(input),
            agent,
            session,
            no_approvals(),
            "local".into(),
            "pwsh".into(),
            None,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("input unavailable"));
    }

    #[tokio::test]
    async fn submits_two_turns_in_one_session_and_exits_idle() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let provider = Arc::new(TwoTurns {
            calls: AtomicUsize::new(0),
            started,
        });
        let agent = Arc::new(Agent::new(provider.clone(), "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());

        submit(&sender, "first");
        assert_eq!(notified.recv().await, Some(1));
        drop(session.lock().await);
        submit(&sender, "second");
        assert_eq!(notified.recv().await, Some(2));
        drop(session.lock().await);
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(!app.active);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        assert_eq!(session.lock().await.history.len(), 4);
        assert_eq!(
            app.entries
                .iter()
                .filter(|entry| entry.kind == EntryKind::User)
                .count(),
            2
        );
        assert!(app.entries.iter().any(|entry| entry.text == "reply 2"));
    }

    #[tokio::test]
    async fn ctrl_c_cancels_an_active_turn_then_allows_idle_exit() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let agent = Arc::new(Agent::new(Arc::new(PendingTurn { started }), "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());

        submit(&sender, "cancel me");
        assert_eq!(notified.recv().await, Some(()));
        sender
            .send(Ok(Event::Key(KeyEvent::new(
                KeyCode::Char('c'),
                KeyModifiers::CONTROL,
            ))))
            .unwrap();
        drop(session.lock().await);
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(!app.active);
        assert!(app
            .entries
            .iter()
            .any(|entry| entry.text == "Turn cancelled"));
        assert_eq!(session.lock().await.history.len(), 1);
    }

    #[tokio::test]
    async fn tool_output_reaches_the_tui_during_a_turn() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let provider = Arc::new(ToolTurn {
            requests: AtomicUsize::new(0),
            started,
        });
        let agent = Arc::new(Agent::new(provider, "local", 4));
        let mut tools = ToolRegistry::default();
        tools.register(Arc::new(StreamingTool)).unwrap();
        let session = Arc::new(Mutex::new(Session::new("", tools)));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());

        submit(&sender, "inspect");
        assert_eq!(notified.recv().await, Some(()));
        drop(session.lock().await);
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app
            .entries
            .iter()
            .any(|entry| entry.kind == EntryKind::Tool && entry.text.contains("mock")));
        assert!(app
            .entries
            .iter()
            .any(|entry| entry.kind == EntryKind::Stdout && entry.text.contains("checking")));
        assert!(app
            .entries
            .iter()
            .any(|entry| entry.kind == EntryKind::Stderr && entry.text.contains("notice")));
        assert!(app.entries.iter().any(|entry| entry.text == "inspected"));
        assert_eq!(session.lock().await.history.len(), 4);
    }

    /// A receiver whose approver is gone, for agents that never ask.
    fn no_approvals() -> mpsc::UnboundedReceiver<ApprovalRequest> {
        mpsc::unbounded_channel().1
    }

    fn spawn_driver(
        agent: Arc<Agent>,
        session: Arc<Mutex<Session>>,
        approvals: mpsc::UnboundedReceiver<ApprovalRequest>,
    ) -> (
        mpsc::UnboundedSender<io::Result<Event>>,
        JoinHandle<Result<App>>,
    ) {
        let (sender, receiver) = mpsc::unbounded_channel();
        let input = stream::unfold(receiver, |mut receiver| async move {
            receiver.recv().await.map(|event| (event, receiver))
        });
        let driver = tokio::spawn(async move {
            let mut terminal = Terminal::new(TestBackend::new(60, 14)).unwrap();
            drive(
                &mut terminal,
                &mut Box::pin(input),
                agent,
                session,
                approvals,
                "local".into(),
                "pwsh".into(),
                None,
            )
            .await
        });
        (sender, driver)
    }

    #[tokio::test]
    async fn keys_right_behind_enter_are_pasted_instead_of_submitted() {
        let (agent, session) = idle_agent();
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());
        submit(&sender, "line1");
        for character in "line2".chars() {
            send_key(&sender, KeyCode::Char(character));
        }
        sender.send(Ok(Event::Paste("\r\nthird".into()))).unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.input_text(), "line1\nline2\nthird");
        assert!(!app
            .entries
            .iter()
            .any(|entry| entry.kind == EntryKind::User));
        assert!(session.lock().await.history.is_empty());
    }

    #[tokio::test]
    async fn clear_command_forgets_the_conversation() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let provider = Arc::new(TwoTurns {
            calls: AtomicUsize::new(0),
            started,
        });
        let agent = Arc::new(Agent::new(provider, "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());
        submit(&sender, "first");
        assert_eq!(notified.recv().await, Some(1));
        drop(session.lock().await);
        submit(&sender, "/clear");
        tokio::time::sleep(Duration::from_millis(100)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(session.lock().await.history.is_empty());
        assert_eq!(app.entries.len(), 1);
        assert_eq!(app.entries[0].text, "Conversation cleared");
    }

    struct GuardedTool(AtomicUsize);

    #[async_trait]
    impl Tool for GuardedTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::new("mock", "Change things", json!({"type":"object"}))
        }

        fn requires_approval(&self) -> bool {
            true
        }

        async fn execute(&self, _: Value, _: ToolContext) -> Result<ToolResponse, ToolError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ToolResponse::success("changed"))
        }
    }

    #[tokio::test]
    async fn declined_calls_do_not_run_and_the_turn_continues() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let provider = Arc::new(ToolTurn {
            requests: AtomicUsize::new(0),
            started,
        });
        let (approver, approvals) = mpsc::unbounded_channel();
        let agent = Arc::new(
            Agent::new(provider, "local", 4).with_approver(Arc::new(ChannelApprover(approver))),
        );
        let tool = Arc::new(GuardedTool(AtomicUsize::new(0)));
        let mut tools = ToolRegistry::default();
        tools.register(tool.clone()).unwrap();
        let session = Arc::new(Mutex::new(Session::new("", tools)));
        let (sender, driver) = spawn_driver(agent, session.clone(), approvals);

        submit(&sender, "change");
        assert_eq!(notified.recv().await, Some(()));
        // Let the call reach its approval prompt; unrelated keys must not answer it.
        tokio::time::sleep(Duration::from_millis(100)).await;
        send_key(&sender, KeyCode::Char('x'));
        send_key(&sender, KeyCode::Char('n'));
        drop(session.lock().await);
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(tool.0.load(Ordering::SeqCst), 0);
        assert!(app
            .entries
            .iter()
            .any(|entry| entry.kind == EntryKind::Error && entry.text.contains("declined")));
        assert!(app.entries.iter().any(|entry| entry.text == "inspected"));
        let session = session.lock().await;
        assert!(matches!(
            &session.history[2],
            Message::Tool { content, .. } if content.contains("declined")
        ));
    }

    #[tokio::test]
    async fn slash_commands_switch_model_sandbox_compact_and_quit() {
        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![
            crate::test_support::response(vec![
                CompletionDelta::AssistantText(
                    "1. Primary Goal\nTest\n2. Technical Constraints\nNone\n3. Completed Changes & Files Modified\nNone\n4. Current State / Failing Tests\nOK\n5. Immediate Next Step\nDone".into(),
                ),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Arc::new(Agent::new(provider, "local", 4).with_context_window(1000));
        let mut session_val = Session::new("sys", ToolRegistry::default());
        session_val.push_message(Message::User {
            content: "first".into(),
        });
        session_val.push_message(Message::Assistant {
            content: Some("a".repeat(2000)),
            reasoning_content: None,
            tool_calls: vec![],
        });
        session_val.push_message(Message::User {
            content: "second".into(),
        });
        session_val.push_message(Message::Assistant {
            content: Some("ok".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        let session = Arc::new(Mutex::new(session_val));
        let (sender, driver) = spawn_driver(agent.clone(), session.clone(), no_approvals());

        submit(&sender, "/model gpt-test");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/sandbox read-only");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/compact");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/quit");

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(agent.model(), "gpt-test");
        assert_eq!(app.model, "gpt-test");
        assert_eq!(app.sandbox_mode, SandboxMode::ReadOnly);
        assert!(app
            .entries
            .iter()
            .any(|e| e.text.contains("Compacted context")));
    }
}
