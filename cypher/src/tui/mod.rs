pub mod app;
mod input;
mod prompt;
mod search;
mod selection;
pub mod theme;
pub mod ui;

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Stdout, Write};
use std::path::{Path, PathBuf};
#[cfg(not(windows))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use crossterm::cursor::Show;
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, EventStream, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEventKind,
};
#[cfg(not(windows))]
use crossterm::event::{
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
#[cfg(not(windows))]
use crossterm::terminal::supports_keyboard_enhancement;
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

use self::app::{Action, App, EntryKind, SLASH_COMMANDS};
use self::selection::TranscriptAction;
use crate::agent::compact;
use crate::agent::events::{AgentError, AgentEvent};
use crate::agent::runtime::{Agent, ApprovalDecision, ApprovalPrompt, Approver, TurnOutcome};
use crate::agent::session::{
    list_sessions, mention_paths, resolve_session_path, SaveOutcome, Session, LATEST_SESSION_ID,
};
use crate::cli::{build_tool_registry, new_shell};
use crate::config::{AgentMode, PresetConfig, SandboxMode, ThemeName, WorkspaceConfig};
use crate::llm::{Message, PromptContext, UserPrompt};
use crate::tools::shell::Shell;
use crate::tools::{Tool, ToolRegistry};
use crate::workspace::Workspace;

// Keys arriving this soon after Enter are a paste, so Enter becomes a newline.
const PASTE_WINDOW: Duration = Duration::from_millis(15);

#[cfg(not(windows))]
static KEYBOARD_ENHANCED: AtomicBool = AtomicBool::new(false);
#[cfg(not(windows))]
static MODIFY_OTHER_KEYS: AtomicBool = AtomicBool::new(false);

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
        #[cfg(not(windows))]
        enable_keyboard_disambiguation();
        match Terminal::new(CrosstermBackend::new(io::stdout())) {
            Ok(terminal) => Ok(Self(terminal)),
            Err(error) => {
                restore_terminal();
                Err(error).context("cannot initialize terminal")
            }
        }
    }
}

#[cfg(not(windows))]
fn enable_keyboard_disambiguation() {
    if supports_keyboard_enhancement().unwrap_or(false)
        && execute!(
            io::stdout(),
            PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES)
        )
        .is_ok()
    {
        KEYBOARD_ENHANCED.store(true, Ordering::Relaxed);
        return;
    }
    let mut out = io::stdout();
    if out
        .write_all(b"\x1b[>4;1m")
        .and_then(|()| out.flush())
        .is_ok()
    {
        MODIFY_OTHER_KEYS.store(true, Ordering::Relaxed);
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

fn restore_terminal() {
    #[cfg(not(windows))]
    {
        if KEYBOARD_ENHANCED.swap(false, Ordering::Relaxed) {
            let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
        }
        if MODIFY_OTHER_KEYS.swap(false, Ordering::Relaxed) {
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[>4;0m").and_then(|()| out.flush());
        }
        let _ = execute!(io::stdout(), crossterm::event::DisableBracketedPaste);
    }
    let _ = execute!(
        io::stdout(),
        DisableMouseCapture,
        LeaveAlternateScreen,
        Show
    );
    let _ = disable_raw_mode();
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

pub struct RunOptions {
    pub model: String,
    pub workspace: WorkspaceConfig,
    pub theme: ThemeName,
    pub presets: BTreeMap<String, PresetConfig>,
    pub sessions_dir: Option<PathBuf>,
    pub confirm: bool,
    pub shell: Option<Arc<Shell>>,
}

pub async fn run(agent: Agent, session: Session, opts: RunOptions) -> Result<Option<Arc<Shell>>> {
    let (approver, approvals) = mpsc::unbounded_channel();
    let agent = agent
        .with_approver(Arc::new(ChannelApprover(approver)))
        .with_precall_confirmation(opts.confirm);
    let mut terminal = TerminalGuard::enter()?;
    let _panic_restore = PanicRestore::install();
    let mut input = EventStream::new();
    let mut state = TuiState {
        workspace: opts.workspace,
        theme: opts.theme,
        presets: opts.presets,
        sessions_dir: opts.sessions_dir,
        shell: opts.shell,
    };
    drive(
        &mut terminal.0,
        &mut input,
        Arc::new(agent),
        Arc::new(Mutex::new(session)),
        approvals,
        opts.model,
        &mut state,
    )
    .await?;
    Ok(state.shell)
}

struct TuiState {
    workspace: WorkspaceConfig,
    theme: ThemeName,
    presets: BTreeMap<String, PresetConfig>,
    sessions_dir: Option<PathBuf>,
    shell: Option<Arc<Shell>>,
}

impl TuiState {
    fn shell_name(&self) -> String {
        self.shell
            .as_ref()
            .map(|sh| sh.definition().name().to_owned())
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    "pwsh".to_owned()
                } else {
                    "bash".to_owned()
                }
            })
    }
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

async fn drive<B, S>(
    terminal: &mut Terminal<B>,
    input: &mut S,
    agent: Arc<Agent>,
    session: Arc<Mutex<Session>>,
    mut approvals: mpsc::UnboundedReceiver<ApprovalRequest>,
    model: String,
    state: &mut TuiState,
) -> Result<App>
where
    B: Backend,
    S: Stream<Item = io::Result<Event>> + Unpin,
{
    let sandbox_mode = state
        .shell
        .as_ref()
        .map_or(state.workspace.sandbox_mode, |s| s.sandbox_mode());
    let (mode, current_tokens, history_snapshot, persistence_failed, startup_warning, session_name) = {
        let mut locked = session.lock().await;
        (
            locked.mode(),
            locked.current_tokens(),
            locked.history.clone(),
            locked.persistence_error().is_some(),
            locked.take_persistence_warning(),
            locked.saved_name().map(str::to_owned),
        )
    };
    let mut app = App::new(model, state.shell_name())
        .with_mode(mode)
        .with_sandbox_mode(sandbox_mode)
        .with_theme(state.theme)
        .with_context_window(agent.context_window().unwrap_or(0));
    app.workspace_root = Some(state.workspace.root.clone());
    app.session_name = session_name;
    refresh_recent_sessions(&mut app, state);
    app.current_tokens = current_tokens;
    app.persistence_failed = persistence_failed;
    if !history_snapshot.is_empty() {
        app.load_history(&history_snapshot);
    }
    if let Some(warning) = startup_warning {
        app.push(EntryKind::Warning, warning);
    }
    if state.workspace.root.is_dir() {
        app.refresh_workspace_files(&state.workspace.root);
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
    let mut spinner_ticks: u8 = 0;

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
                            match submit(&mut app, &agent, &session, &sender, state).await {
                                SubmitOutcome::Turn(t) => turn = Some(t),
                                SubmitOutcome::Quit => break Ok(()),
                                SubmitOutcome::None => {}
                            }
                        }
                    }
                    match app.key(key) {
                        Action::None => {}
                        Action::Quit => break Ok(()),
                        Action::ToggleMouse => toggle_mouse(&mut app),
                        Action::SetTheme(theme) => {
                            app.theme = theme;
                            state.theme = theme;
                            app.push(
                                EntryKind::Status,
                                format!("Theme switched to {}", theme.as_str()),
                            );
                        }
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
                Some(Ok(Event::Mouse(mouse))) if app.mouse_capture => {
                    match mouse.kind {
                        MouseEventKind::ScrollUp => {
                            app.scroll_up(3);
                            dirty = true;
                        }
                        MouseEventKind::ScrollDown => {
                            app.scroll_down(3);
                            dirty = true;
                        }
                        MouseEventKind::Down(MouseButton::Left)
                        | MouseEventKind::Drag(MouseButton::Left)
                        | MouseEventKind::Up(MouseButton::Left) if app.approval.is_none() && app.theme_picker.is_none() && app.completions().is_empty() => {
                            match app.selection.mouse(mouse) {
                                Some(TranscriptAction::Copy(text)) => copy_text(&mut app, &text),
                                Some(TranscriptAction::ToggleTool(id)) => app.toggle_tool(id),
                                None => {}
                            }
                            dirty = true;
                        }
                        _ => {}
                    }
                }
                Some(Ok(Event::Resize(_, _))) => {
                    app.selection = Default::default();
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
                match submit(&mut app, &agent, &session, &sender, state).await {
                    SubmitOutcome::Turn(t) => turn = Some(t),
                    SubmitOutcome::Quit => break Ok(()),
                    SubmitOutcome::None => {}
                }
                dirty = true;
            }
            _ = ticker.tick() => {
                if app.notice.as_ref().is_some_and(|(_, start)| start.elapsed() >= Duration::from_secs(3)) {
                    app.notice = None;
                    dirty = true;
                }
                if turn.as_ref().is_some_and(|(_, handle)| handle.is_finished()) {
                    if let Some((_, handle)) = turn.take() {
                        if let Err(error) = handle.await {
                            approval = None;
                            while approvals.try_recv().is_ok() {}
                            app.apply(AgentEvent::Error(AgentError::Runtime(format!("agent task failed: {error}"))));
                            dirty = true;
                        }
                    }
                }
                if app.active {
                    spinner_ticks = spinner_ticks.wrapping_add(1);
                    if spinner_ticks >= 4 {
                        spinner_ticks = 0;
                        app.advance_spinner();
                        dirty = true;
                    }
                } else {
                    spinner_ticks = 0;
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
                    while approvals.try_recv().is_ok() {}
                    if let Some((_, handle)) = turn.take() {
                        if let Err(error) = handle.await {
                            app.push(EntryKind::Error, format!("agent task failed: {error}"));
                        }
                    }
                    let mut locked = session.lock().await;
                    app.current_tokens = locked.current_tokens();
                    sync_session_persistence(&mut app, &mut locked);
                    if app.mode == AgentMode::Agent && state.workspace.root.is_dir() {
                        app.refresh_workspace_files(&state.workspace.root);
                    }
                }
                dirty = true;
            }
            // After events, so the call being approved is already on screen.
            Some((prompt, answer)) = approvals.recv(), if approval.is_none() => {
                if app.active && !answer.is_closed() {
                    app.request_approval(prompt);
                    approval = Some(answer);
                    dirty = true;
                }
            }
        }
    };
    drop(approval);
    drop(approvals);
    drop(events);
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
    state: &mut TuiState,
) -> SubmitOutcome {
    let prompt = app.take_input();
    let trimmed = prompt.trim();
    if trimmed.starts_with('/') {
        let (cmd, arg) = match trimmed.split_once(char::is_whitespace) {
            Some((c, rest)) => (c, rest.trim()),
            None => (trimmed, ""),
        };
        match cmd {
            "/help" => {
                let mut text = String::from("Commands:\n");
                for (name, desc) in SLASH_COMMANDS {
                    text.push_str(&format!("  {name:<11} {desc}\n"));
                }
                text.push_str("Shortcuts:\n  Ctrl+F      Find in transcript: Up/Down navigate, Esc returns\n  Ctrl+T      Toggle thinking blocks\n  Ctrl+O      Toggle all tool output\n  F3          Browse tools: Up/Down select, Enter toggles, Esc returns\n  Tab         Complete /command or @file\n  Up/Down     Browse matches or input history\n  Esc         Dismiss completions, clear input, then quit if idle\n  Ctrl+C      Cancel turn, clear idle input, or quit if empty\n  PgUp/PgDn   Scroll one transcript page\n  Draft during a turn; press Enter when idle to send.");
                app.push(EntryKind::Status, text);
                return SubmitOutcome::None;
            }
            "/clear" => {
                let mut locked = session.lock().await;
                locked.clear();
                app.session_name = None;
                app.current_tokens = locked.current_tokens();
                app.clear();
                sync_session_persistence(app, &mut locked);
                refresh_recent_sessions(app, state);
                return SubmitOutcome::None;
            }
            "/quit" => return SubmitOutcome::Quit,
            "/thinking" => {
                app.toggle_thinking();
                return SubmitOutcome::None;
            }
            "/mouse" => {
                toggle_mouse(app);
                return SubmitOutcome::None;
            }
            "/copy" => {
                let want_code = arg.eq_ignore_ascii_case("code");
                let target = copy_target(&session.lock().await.history, want_code);
                match target {
                    Some(text) if !text.is_empty() => copy_text(app, &text),
                    _ => app.notify(if want_code {
                        "No assistant code block to copy".into()
                    } else {
                        "No assistant message to copy".into()
                    }),
                }
                return SubmitOutcome::None;
            }
            "/mode" => {
                if arg.is_empty() {
                    app.push(
                        EntryKind::Status,
                        format!("Current mode: {}", app.mode.as_str()),
                    );
                } else {
                    match AgentMode::parse(arg) {
                        Ok(mode) => match switch_mode(app, session, state, mode).await {
                            Ok(prompt_updated) => {
                                let detail = if prompt_updated {
                                    format!(" (system prompt: {})", mode.default_system_prompt())
                                } else {
                                    " (kept custom system prompt)".to_owned()
                                };
                                app.push(
                                    EntryKind::Status,
                                    format!("Switched to {} mode{detail}", mode.as_str()),
                                );
                            }
                            Err(err) => {
                                app.push(EntryKind::Error, format!("Cannot switch mode: {err:#}"));
                            }
                        },
                        Err(err) => app.push(EntryKind::Error, err.to_string()),
                    }
                }
                return SubmitOutcome::None;
            }
            "/system" => {
                if arg.is_empty() {
                    let current = session
                        .lock()
                        .await
                        .system_prompt()
                        .unwrap_or("(none)")
                        .to_owned();
                    app.push(EntryKind::Status, format!("System prompt: {current}"));
                } else {
                    let mut locked = session.lock().await;
                    locked.set_system_prompt(arg);
                    app.current_tokens = locked.current_tokens();
                    app.push(EntryKind::Status, "System prompt updated".to_owned());
                    sync_session_persistence(app, &mut locked);
                }
                return SubmitOutcome::None;
            }
            "/preset" => {
                if arg.is_empty() {
                    let names: Vec<_> = state.presets.keys().cloned().collect();
                    let list = if names.is_empty() {
                        "(none configured)".to_owned()
                    } else {
                        names.join(", ")
                    };
                    app.push(EntryKind::Status, format!("Available presets: {list}"));
                } else if let Some(preset) = state.presets.get(arg).cloned() {
                    if let Some(mode) = preset.mode {
                        if let Err(err) = switch_mode(app, session, state, mode).await {
                            app.push(EntryKind::Error, format!("Preset failed: {err:#}"));
                            return SubmitOutcome::None;
                        }
                    }
                    let mut locked = session.lock().await;
                    locked.set_system_prompt(preset.system_prompt);
                    app.current_tokens = locked.current_tokens();
                    app.push(
                        EntryKind::Status,
                        format!("Applied preset '{arg}' ({} mode)", app.mode.as_str()),
                    );
                    sync_session_persistence(app, &mut locked);
                } else {
                    app.push(EntryKind::Error, format!("Unknown preset '{arg}'"));
                }
                return SubmitOutcome::None;
            }
            "/attach" => {
                if arg.is_empty() {
                    if app.pending_attachments.is_empty() {
                        app.push(
                            EntryKind::Status,
                            "Usage: /attach <workspace-path>".to_owned(),
                        );
                    } else {
                        let names: Vec<_> = app
                            .pending_attachments
                            .iter()
                            .map(|(p, _)| p.as_str())
                            .collect();
                        app.push(
                            EntryKind::Status,
                            format!("Pending attachments: {}", names.join(", ")),
                        );
                    }
                } else {
                    match read_workspace_attachment(&state.workspace.root, arg) {
                        Ok((rel, text)) => {
                            let bytes = text.len();
                            app.pending_attachments.push((rel.clone(), text));
                            app.notify(format!("Attached {rel} ({bytes} bytes) for next message"));
                        }
                        Err(err) => app.push(EntryKind::Error, format!("Attach failed: {err:#}")),
                    }
                }
                return SubmitOutcome::None;
            }
            "/export" => {
                if arg.is_empty() {
                    app.push(EntryKind::Status, "Usage: /export <filename.md>".to_owned());
                } else {
                    let history = session.lock().await.history.clone();
                    match export_markdown(&state.workspace.root, arg, &history) {
                        Ok(path) => app.push(
                            EntryKind::Status,
                            format!("Exported conversation to {}", path.display()),
                        ),
                        Err(err) => app.push(EntryKind::Error, format!("Export failed: {err:#}")),
                    }
                }
                return SubmitOutcome::None;
            }
            "/save" => {
                if arg.is_empty() {
                    let msg = match session.lock().await.saved_name() {
                        Some(name) => format!("Current session is saved as '{name}'"),
                        None => "Usage: /save [--force] <name>".to_owned(),
                    };
                    app.push(EntryKind::Status, msg);
                    return SubmitOutcome::None;
                }
                let Some(dir) = state.sessions_dir.as_ref() else {
                    app.push(
                        EntryKind::Error,
                        "Sessions directory unavailable".to_owned(),
                    );
                    return SubmitOutcome::None;
                };
                let (raw_name, force) = match parse_save_args(arg) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        app.push(EntryKind::Error, format!("Save failed: {err:#}"));
                        return SubmitOutcome::None;
                    }
                };
                let model = agent.model();
                let mut locked = session.lock().await;
                match locked.save_as(
                    dir,
                    &raw_name,
                    Some(&state.workspace.root),
                    Some(&model),
                    force,
                ) {
                    Ok(SaveOutcome::Saved { name, .. }) => {
                        app.session_name = Some(name.clone());
                        sync_session_persistence(app, &mut locked);
                        drop(locked);
                        refresh_recent_sessions(app, state);
                        app.push(EntryKind::Status, format!("Saved session as '{name}'"));
                    }
                    Ok(SaveOutcome::AlreadySaved { name, .. }) => {
                        app.session_name = Some(name.clone());
                        app.push(
                            EntryKind::Status,
                            format!("Session is already saved as '{name}'"),
                        );
                    }
                    Err(err) => app.push(EntryKind::Error, format!("Save failed: {err:#}")),
                }
                return SubmitOutcome::None;
            }
            "/sessions" => {
                let Some(dir) = state.sessions_dir.as_ref() else {
                    app.push(
                        EntryKind::Error,
                        "Sessions directory unavailable".to_owned(),
                    );
                    return SubmitOutcome::None;
                };
                match list_sessions(dir) {
                    Ok(sessions) if sessions.is_empty() => {
                        app.push(EntryKind::Status, "No saved sessions".to_owned());
                    }
                    Ok(sessions) => {
                        let mut out = String::from("Recent sessions:\n");
                        for s in sessions.into_iter().take(12) {
                            let mode = s.mode.map_or("agent", AgentMode::as_str);
                            let model = s.model.as_deref().unwrap_or("-");
                            let preview = if s.preview.is_empty() {
                                "(empty)"
                            } else {
                                s.preview.as_str()
                            };
                            let label = if s.is_latest {
                                format!("{} (unsaved)", s.id)
                            } else {
                                s.id
                            };
                            out.push_str(&format!(
                                "  {}  [{} / {}]  {} msgs  {}\n",
                                label, mode, model, s.message_count, preview
                            ));
                        }
                        app.push(EntryKind::Status, out.trim_end().to_owned());
                    }
                    Err(err) => {
                        app.push(EntryKind::Error, format!("Cannot list sessions: {err:#}"))
                    }
                }
                return SubmitOutcome::None;
            }
            "/resume" => {
                let Some(dir) = state.sessions_dir.as_ref() else {
                    app.push(
                        EntryKind::Error,
                        "Sessions directory unavailable".to_owned(),
                    );
                    return SubmitOutcome::None;
                };
                let target = (!arg.is_empty()).then_some(arg);
                match resolve_session_path(dir, target).and_then(|path| {
                    let loaded = Session::load(&path, ToolRegistry::default(), None)?;
                    Ok((path, loaded))
                }) {
                    Ok((path, mut loaded)) => {
                        let loaded_mode = loaded.mode();
                        if loaded_mode == AgentMode::Agent {
                            if let Err(err) = ensure_agent_shell(state).await {
                                app.push(EntryKind::Error, format!("Resume failed: {err:#}"));
                                return SubmitOutcome::None;
                            }
                            let active_shell = state.shell.as_ref().unwrap().clone();
                            match build_tool_registry(&state.workspace, active_shell.clone()) {
                                Ok(tools) => loaded.tools = tools,
                                Err(err) => {
                                    app.push(EntryKind::Error, format!("Resume failed: {err:#}"));
                                    return SubmitOutcome::None;
                                }
                            }
                            let active_sandbox = active_shell.sandbox_mode();
                            state.workspace.sandbox_mode = active_sandbox;
                            app.sandbox_mode = active_sandbox;
                            loaded.set_extra_system_context(Some(
                                crate::context::build_agent_context(
                                    &state.workspace.root,
                                    active_sandbox,
                                ),
                            ));
                        }
                        app.pending_attachments.clear();
                        app.mode = loaded_mode;
                        app.current_tokens = loaded.current_tokens();
                        app.session_name = loaded.saved_name().map(str::to_owned);
                        app.reload_from_history(&loaded.history);
                        let label = loaded
                            .saved_name()
                            .map(str::to_owned)
                            .or_else(|| {
                                path.file_name()
                                    .and_then(|n| n.to_str())
                                    .is_some_and(|n| n.eq_ignore_ascii_case("latest.jsonl"))
                                    .then(|| LATEST_SESSION_ID.to_owned())
                            })
                            .unwrap_or_else(|| {
                                path.file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or("session")
                                    .to_owned()
                            });
                        let mut locked = session.lock().await;
                        *locked = loaded;
                        app.push(
                            EntryKind::Status,
                            format!("Resumed {label} ({} mode)", loaded_mode.as_str()),
                        );
                        sync_session_persistence(app, &mut locked);
                        drop(locked);
                        refresh_recent_sessions(app, state);
                    }
                    Err(err) => app.push(EntryKind::Error, format!("Resume failed: {err:#}")),
                }
                return SubmitOutcome::None;
            }
            "/retry" => {
                let prev_prompt = {
                    let mut locked = session.lock().await;
                    locked.rewind_last_user_turn()
                };
                let Some(prev_prompt) = prev_prompt else {
                    app.notify("Nothing to retry".into());
                    return SubmitOutcome::None;
                };
                let (history, tokens) = {
                    let locked = session.lock().await;
                    (locked.history.clone(), locked.current_tokens())
                };
                app.reload_from_history(&history);
                app.current_tokens = tokens;
                {
                    let mut locked = session.lock().await;
                    sync_session_persistence(app, &mut locked);
                }
                return start_turn(app, agent, session, sender, prev_prompt);
            }
            "/edit" => {
                let prev_prompt = {
                    let mut locked = session.lock().await;
                    locked.rewind_last_user_turn()
                };
                let Some(prev_prompt) = prev_prompt else {
                    app.notify("No previous user prompt to edit".into());
                    return SubmitOutcome::None;
                };
                let (history, tokens) = {
                    let locked = session.lock().await;
                    (locked.history.clone(), locked.current_tokens())
                };
                app.reload_from_history(&history);
                app.current_tokens = tokens;
                app.pending_attachments = prev_prompt
                    .context
                    .map(|ctx| ctx.attachments)
                    .unwrap_or_default();
                app.set_input_text(&prev_prompt.content);
                app.notify("Loaded previous prompt into input".into());
                {
                    let mut locked = session.lock().await;
                    sync_session_persistence(app, &mut locked);
                }
                return SubmitOutcome::None;
            }
            "/undo" => {
                let undone = {
                    let mut locked = session.lock().await;
                    locked.rewind_last_user_turn()
                };
                if undone.is_none() {
                    app.notify("Nothing to undo".into());
                    return SubmitOutcome::None;
                }
                let (history, tokens) = {
                    let locked = session.lock().await;
                    (locked.history.clone(), locked.current_tokens())
                };
                app.reload_from_history(&history);
                app.current_tokens = tokens;
                app.notify("Removed last turn".into());
                {
                    let mut locked = session.lock().await;
                    sync_session_persistence(app, &mut locked);
                }
                if app.entries.is_empty() {
                    refresh_recent_sessions(app, state);
                }
                return SubmitOutcome::None;
            }
            "/compact" => {
                let context_window = agent.context_window().unwrap_or(128_000);
                let model = agent.model();
                app.begin_background_task("Compacting context…");
                let token = CancellationToken::new();
                let handle = tokio::spawn({
                    let agent = agent.clone();
                    let session = session.clone();
                    let sender = sender.clone();
                    let cancellation = token.clone();
                    async move {
                        let mut locked = session.lock().await;
                        match compact::compact_session(
                            agent.provider().as_ref(),
                            &model,
                            &mut locked,
                            context_window,
                            &cancellation,
                        )
                        .await
                        {
                            Ok(Some(stats)) => {
                                let _ = sender
                                    .send(AgentEvent::Status(format!(
                                        "Compacted context: {} -> {} tokens ({} messages summarized)",
                                        stats.before_tokens,
                                        stats.after_tokens,
                                        stats.compacted_messages
                                    )))
                                    .await;
                                let _ = sender.send(AgentEvent::Completed).await;
                                Ok(TurnOutcome::Completed)
                            }
                            Ok(None) => {
                                let _ = sender
                                    .send(AgentEvent::Status("Nothing to compact".to_owned()))
                                    .await;
                                let _ = sender.send(AgentEvent::Completed).await;
                                Ok(TurnOutcome::Completed)
                            }
                            Err(_) if cancellation.is_cancelled() => {
                                let _ = sender.send(AgentEvent::Cancelled).await;
                                Ok(TurnOutcome::Cancelled)
                            }
                            Err(error) => {
                                let err =
                                    AgentError::Runtime(format!("Compaction failed: {error:#}"));
                                let _ = sender.send(AgentEvent::Error(err.clone())).await;
                                Err(err)
                            }
                        }
                    }
                });
                return SubmitOutcome::Turn((token, handle));
            }
            "/model" => {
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
            "/sandbox" => {
                if arg.is_empty() {
                    app.push(
                        EntryKind::Status,
                        format!("Current sandbox mode: {}", app.sandbox_mode.as_str()),
                    );
                } else {
                    match SandboxMode::parse(arg) {
                        Ok(mode) => {
                            if let Some(shell) = state.shell.as_ref() {
                                shell.set_sandbox_mode(mode).await;
                            }
                            state.workspace.sandbox_mode = mode;
                            app.sandbox_mode = mode;
                            if app.mode == AgentMode::Agent {
                                session.lock().await.set_extra_system_context(Some(
                                    crate::context::build_agent_context(
                                        &state.workspace.root,
                                        mode,
                                    ),
                                ));
                            }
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
            "/theme" => {
                if arg.is_empty() {
                    app.open_theme_picker();
                } else {
                    match ThemeName::parse(arg) {
                        Ok(theme) => {
                            app.theme = theme;
                            state.theme = theme;
                            app.push(
                                EntryKind::Status,
                                format!("Theme switched to {}", theme.as_str()),
                            );
                        }
                        Err(error) => app.push(EntryKind::Error, error.to_string()),
                    }
                }
                return SubmitOutcome::None;
            }
            _ => {
                app.push(
                    EntryKind::Error,
                    format!("Unknown command '{cmd}'. Type /help for commands."),
                );
                return SubmitOutcome::None;
            }
        }
    }

    let attachments = std::mem::take(&mut app.pending_attachments);
    let mentions = if app.mode == AgentMode::Agent {
        resolve_at_mentions(&state.workspace.root, &prompt, &attachments)
    } else {
        Vec::new()
    };
    let mut prompt = UserPrompt::from(prompt);
    if !attachments.is_empty() || !mentions.is_empty() {
        prompt.context = Some(PromptContext {
            attachments,
            mentions,
        });
    }
    start_turn(app, agent, session, sender, prompt)
}

fn start_turn(
    app: &mut App,
    agent: &Arc<Agent>,
    session: &Arc<Mutex<Session>>,
    sender: &mpsc::Sender<AgentEvent>,
    prompt: UserPrompt,
) -> SubmitOutcome {
    app.begin_turn(prompt.content.clone());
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

fn parse_save_args(arg: &str) -> Result<(String, bool)> {
    let mut name: Option<&str> = None;
    let mut force = false;
    for token in arg.split_whitespace() {
        match token {
            "--force" | "-f" => force = true,
            other if other.starts_with('-') => {
                anyhow::bail!("unknown option '{other}'; usage: /save [--force] <name>")
            }
            other => {
                if name.is_some() {
                    anyhow::bail!("session name cannot contain spaces; use hyphens instead");
                }
                name = Some(other);
            }
        }
    }
    let name = name.ok_or_else(|| anyhow::anyhow!("usage: /save [--force] <name>"))?;
    Ok((name.to_owned(), force))
}

fn refresh_recent_sessions(app: &mut App, state: &TuiState) {
    const LIMIT: usize = 5;
    let Some(dir) = state.sessions_dir.as_ref() else {
        app.saved_sessions.clear();
        app.recent_sessions.clear();
        return;
    };
    let all = list_sessions(dir).unwrap_or_default();
    app.saved_sessions = all.clone();
    let ws = state.workspace.root.display().to_string();
    let matching: Vec<_> = all
        .iter()
        .filter(|s| s.workspace.as_deref() == Some(ws.as_str()))
        .take(LIMIT)
        .cloned()
        .collect();
    app.recent_sessions = if matching.is_empty() {
        all.into_iter().take(LIMIT).collect()
    } else {
        matching
    };
}

fn sync_session_persistence(app: &mut App, session: &mut Session) {
    app.persistence_failed = session.persistence_error().is_some();
    if let Some(warning) = session.take_persistence_warning() {
        app.push(EntryKind::Warning, warning);
    }
}

async fn ensure_agent_shell(state: &mut TuiState) -> Result<()> {
    if state.shell.is_none() {
        let sh = new_shell(&state.workspace)?;
        sh.prewarm().await;
        state.shell = Some(sh);
    }
    Ok(())
}

async fn switch_mode(
    app: &mut App,
    session: &Arc<Mutex<Session>>,
    state: &mut TuiState,
    mode: AgentMode,
) -> Result<bool> {
    let prompt_updated = match mode {
        AgentMode::Agent => {
            ensure_agent_shell(state).await?;
            let active_shell = state.shell.as_ref().unwrap().clone();
            let active_sandbox = active_shell.sandbox_mode();
            let tools = build_tool_registry(&state.workspace, active_shell)?;
            let mut locked = session.lock().await;
            locked.set_mode(AgentMode::Agent);
            let updated = locked.sync_default_system_prompt(mode);
            locked.tools = tools;
            locked.set_extra_system_context(Some(crate::context::build_agent_context(
                &state.workspace.root,
                active_sandbox,
            )));
            app.current_tokens = locked.current_tokens();
            sync_session_persistence(app, &mut locked);
            if state.workspace.root.is_dir() {
                app.refresh_workspace_files(&state.workspace.root);
            }
            updated
        }
        AgentMode::Chat => {
            let mut locked = session.lock().await;
            locked.set_mode(AgentMode::Chat);
            let updated = locked.sync_default_system_prompt(mode);
            locked.tools = ToolRegistry::default();
            locked.set_extra_system_context(None);
            app.current_tokens = locked.current_tokens();
            sync_session_persistence(app, &mut locked);
            updated
        }
    };
    app.mode = mode;
    Ok(prompt_updated)
}

fn read_workspace_attachment(root: &Path, raw: &str) -> Result<(String, String)> {
    let ws = Workspace::new(root)?;
    let path = ws.resolve_existing(Path::new(raw))?;
    let meta = fs::metadata(&path).with_context(|| format!("cannot read {}", path.display()))?;
    if !meta.is_file() {
        anyhow::bail!("{} is not a regular file", path.display());
    }
    if meta.len() > 64 * 1024 {
        anyhow::bail!(
            "file exceeds 64 KiB attachment limit ({} bytes)",
            meta.len()
        );
    }
    let bytes = fs::read(&path)?;
    if bytes.contains(&0) {
        anyhow::bail!("cannot attach binary file");
    }
    let text = String::from_utf8(bytes).context("file is not UTF-8")?;
    let rel = path
        .strip_prefix(ws.root())
        .unwrap_or(&path)
        .to_string_lossy()
        .replace('\\', "/");
    Ok((rel, text))
}

fn resolve_at_mentions(
    root: &Path,
    prompt: &str,
    attachments: &[(String, String)],
) -> Vec<(String, String)> {
    let Ok(ws) = Workspace::new(root) else {
        return Vec::new();
    };
    let mut mentions = Vec::new();
    let mut seen: std::collections::HashSet<_> =
        attachments.iter().map(|(path, _)| path.clone()).collect();
    let mut total_bytes = 0usize;
    for path in mention_paths(prompt) {
        let Ok(abs) = ws.resolve_existing(Path::new(path)) else {
            continue;
        };
        let rel = abs
            .strip_prefix(ws.root())
            .unwrap_or(&abs)
            .to_string_lossy()
            .replace('\\', "/");
        if !seen.insert(rel.clone()) {
            continue;
        }
        let Ok(meta) = fs::metadata(&abs) else {
            continue;
        };
        if !meta.is_file()
            || meta.len() > 16 * 1024
            || total_bytes + (meta.len() as usize) > 32 * 1024
        {
            continue;
        }
        let Ok(bytes) = fs::read(&abs) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        total_bytes += text.len();
        mentions.push((rel, text));
    }
    mentions
}

fn export_markdown(root: &Path, raw: &str, history: &[Message]) -> Result<PathBuf> {
    let ws = Workspace::new(root)?;
    let path = ws.resolve_new_file(Path::new(raw))?;
    let mut md = String::from("# Cypher Conversation\n\n");
    for message in history {
        match message {
            Message::System { content } => {
                md.push_str(&format!("_System:_ {content}\n\n---\n\n"));
            }
            Message::User(prompt) => {
                md.push_str(&format!("## You\n\n{}\n\n", prompt.content));
            }
            Message::Assistant {
                content,
                tool_calls,
                ..
            } => {
                if let Some(text) = content.as_deref().filter(|s| !s.is_empty()) {
                    md.push_str(&format!("## Assistant\n\n{text}\n\n"));
                }
                for call in tool_calls {
                    md.push_str(&format!(
                        "> Tool: `{}` `{}`\n\n",
                        call.function.name, call.function.arguments
                    ));
                }
            }
            Message::Tool { content, .. } => {
                let first = content.lines().next().unwrap_or_default();
                md.push_str(&format!("> Result: `{first}`\n\n"));
            }
        }
    }
    fs::write(&path, md.as_bytes()).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(path)
}

fn toggle_mouse(app: &mut App) {
    let result = if app.mouse_capture {
        execute!(io::stdout(), DisableMouseCapture)
    } else {
        execute!(io::stdout(), EnableMouseCapture)
    };
    if let Err(err) = result {
        app.notify(format!("Cannot toggle mouse capture: {err}"));
        return;
    }
    app.mouse_capture = !app.mouse_capture;
    app.selection = Default::default();
    for entry in &mut app.entries {
        if entry.kind == EntryKind::Assistant {
            entry.height = None;
        }
    }
    app.notify(if app.mouse_capture {
        "Drag to copy · Wheel to scroll".into()
    } else {
        "Native text selection · PgUp/PgDn to scroll · F2 to restore wheel".into()
    });
}

fn copy_target(history: &[Message], want_code: bool) -> Option<String> {
    // The rendered transcript splits and eventually evicts long replies.
    let text = history.iter().rev().find_map(|message| match message {
        Message::Assistant {
            content: Some(text),
            ..
        } if !text.is_empty() => Some(text),
        _ => None,
    })?;
    if want_code {
        ui::last_code_block(text)
    } else {
        Some(text.clone())
    }
}

fn copy_text(app: &mut App, text: &str) {
    app.notify(match copy_to_clipboard(text) {
        Ok("OSC 52") => format!("Sent {} bytes to terminal clipboard via OSC 52", text.len()),
        Ok(method) => format!("Copied {} bytes via {method}", text.len()),
        Err(err) => format!("Copy failed: {err:#}"),
    });
}

fn copy_to_clipboard(text: &str) -> Result<&'static str> {
    let encoded = encode_base64(text.as_bytes());
    let mut stdout = io::stdout();
    let osc_ok = write!(stdout, "\x1b]52;c;{encoded}\x07")
        .and_then(|()| stdout.flush())
        .is_ok();

    #[cfg(target_os = "macos")]
    let candidates: &[(&str, &[&str])] = &[("pbcopy", &[])];
    #[cfg(target_os = "linux")]
    let candidates: &[(&str, &[&str])] = &[
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    #[cfg(windows)]
    let candidates: &[(&str, &[&str])] = &[("clip.exe", &[])];
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    let candidates: &[(&str, &[&str])] = &[];

    for (cmd, args) in candidates {
        if let Ok(mut child) = std::process::Command::new(cmd)
            .args(*args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            let written = child
                .stdin
                .take()
                .is_some_and(|mut stdin| stdin.write_all(text.as_bytes()).is_ok());
            if child.wait().is_ok_and(|s| s.success()) && written {
                return Ok(cmd);
            }
        }
    }

    if osc_ok {
        Ok("OSC 52")
    } else {
        anyhow::bail!("no clipboard utility succeeded")
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0b11) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0b1111) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0b11_1111) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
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

    fn test_state() -> TuiState {
        TuiState {
            workspace: WorkspaceConfig::default(),
            theme: ThemeName::Default,
            presets: crate::config::builtin_presets(),
            sessions_dir: None,
            shell: None,
        }
    }

    #[test]
    fn copies_complete_reply_and_fenced_code_across_display_limits() {
        let code = format!("{}\n\tend", "é".repeat(140_000));
        let reply = format!("```txt\nfirst\n```\n\n~~~rust\n{code}\n~~~\n");
        let history = [Message::Assistant {
            content: Some(reply.clone()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }];
        assert_eq!(copy_target(&history, false), Some(reply));
        assert_eq!(copy_target(&history, true), Some(code));
    }

    #[tokio::test]
    async fn idle_escape_exits_without_starting_an_agent_turn() {
        let (agent, session) = idle_agent();
        let mut terminal = Terminal::new(TestBackend::new(60, 14)).unwrap();
        let input = stream::iter([Ok(Event::Key(KeyEvent::new(
            KeyCode::Esc,
            KeyModifiers::NONE,
        )))]);
        let mut state = test_state();
        let app = drive(
            &mut terminal,
            &mut Box::pin(input),
            agent,
            session.clone(),
            no_approvals(),
            "local".into(),
            &mut state,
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
        let mut state = test_state();
        let error = drive(
            &mut terminal,
            &mut Box::pin(input),
            agent,
            session,
            no_approvals(),
            "local".into(),
            &mut state,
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
        spawn_driver_with_state(agent, session, approvals, test_state())
    }

    fn spawn_driver_with_state(
        agent: Arc<Agent>,
        session: Arc<Mutex<Session>>,
        approvals: mpsc::UnboundedReceiver<ApprovalRequest>,
        mut state: TuiState,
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
            let app = drive(
                &mut terminal,
                &mut Box::pin(input),
                agent,
                session,
                approvals,
                "local".into(),
                &mut state,
            )
            .await;
            if let Some(sh) = state.shell {
                sh.shutdown().await;
            }
            app
        });
        (sender, driver)
    }

    #[tokio::test]
    async fn keys_right_behind_enter_are_pasted_instead_of_submitted() {
        let (started, mut notified) = mpsc::unbounded_channel();
        let provider = TwoTurns {
            calls: AtomicUsize::new(0),
            started,
        };
        let agent = Arc::new(Agent::new(Arc::new(provider), "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());
        submit(&sender, "line1");
        for character in "line2".chars() {
            send_key(&sender, KeyCode::Char(character));
        }
        sender.send(Ok(Event::Paste("\r\nthird".into()))).unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(session.lock().await.history.is_empty());
        send_key(&sender, KeyCode::Enter);
        assert_eq!(notified.recv().await, Some(1));
        drop(session.lock().await);
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.entries[0].text, "line1\nline2\nthird");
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
        assert!(app.entries.is_empty());
        assert!(app
            .notice
            .as_ref()
            .is_some_and(|(msg, _)| msg == "Conversation cleared"));
    }

    #[tokio::test]
    async fn ephemeral_commands_use_transient_notices_while_config_changes_stay_in_transcript() {
        let temp = crate::test_support::TempWorkspace::new();
        fs::write(temp.0.join("notes.txt"), "hello").unwrap();
        let (agent, session) = idle_agent();
        let mut app = App::new("local".into(), "bash".into());
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        let (events, _receiver) = mpsc::channel(8);

        for (cmd, expected) in [
            ("/thinking", "Thinking blocks expanded"),
            ("/copy", "No assistant message to copy"),
            ("/attach notes.txt", "Attached notes.txt (5 bytes)"),
            ("/retry", "Nothing to retry"),
            ("/edit", "No previous user prompt to edit"),
            ("/undo", "Nothing to undo"),
            ("/clear", "Conversation cleared"),
        ] {
            app.set_input_text(cmd);
            super::submit(&mut app, &agent, &session, &events, &mut state).await;
            assert!(
                app.entries.is_empty(),
                "{cmd} should not add transcript entries"
            );
            assert!(
                app.notice
                    .as_ref()
                    .is_some_and(|(msg, _)| msg.contains(expected)),
                "{cmd}: got {:?}",
                app.notice
            );
        }

        // /edit and /undo with a turn present also notify instead of pushing status entries.
        session
            .lock()
            .await
            .push_message(Message::User("hi".into()));
        app.set_input_text("/edit");
        super::submit(&mut app, &agent, &session, &events, &mut state).await;
        assert!(app.entries.is_empty());
        assert!(app
            .notice
            .as_ref()
            .is_some_and(|(msg, _)| msg == "Loaded previous prompt into input"));

        session
            .lock()
            .await
            .push_message(Message::User("again".into()));
        app.set_input_text("/undo");
        super::submit(&mut app, &agent, &session, &events, &mut state).await;
        assert!(app.entries.is_empty());
        assert!(app
            .notice
            .as_ref()
            .is_some_and(|(msg, _)| msg == "Removed last turn"));

        // Persistent context/settings changes stay in the transcript.
        for (cmd, expected) in [
            ("/model other", "Model switched to other"),
            ("/sandbox read-only", "Sandbox mode set to read-only"),
            ("/theme dark", "Theme switched to dark"),
        ] {
            app.set_input_text(cmd);
            super::submit(&mut app, &agent, &session, &events, &mut state).await;
            assert!(app
                .entries
                .iter()
                .any(|e| e.kind == EntryKind::Status && e.text.contains(expected)));
        }
        assert_eq!(app.theme, ThemeName::Dark);
        assert_eq!(state.theme, ThemeName::Dark);

        app.set_input_text("/theme invalid");
        super::submit(&mut app, &agent, &session, &events, &mut state).await;
        assert_eq!(app.theme, ThemeName::Dark);
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Error && e.text.contains("invalid theme")));
    }

    #[tokio::test]
    async fn theme_command_opens_picker_and_applies_or_cancels_selection() {
        let (agent, session) = idle_agent();
        let (events, _rx) = mpsc::channel(8);
        let mut state = test_state();
        let mut app = App::new("local".into(), "bash".into()).with_theme(state.theme);

        // Cancel leaves active theme unchanged.
        app.set_input_text("/theme");
        super::submit(&mut app, &agent, &session, &events, &mut state).await;
        assert!(app.theme_picker.is_some());
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)),
            Action::None
        );
        assert_eq!(app.effective_theme(), ThemeName::Dark);
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE)),
            Action::None
        );
        assert_eq!(app.theme, ThemeName::Default);
        assert_eq!(state.theme, ThemeName::Default);

        // Confirm via drive() updates both app.theme and state.theme and logs status.
        let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();
        let input = stream::iter([
            Ok(Event::Paste("/theme".into())),
            Ok(Event::Key(KeyEvent::new(
                KeyCode::Enter,
                KeyModifiers::NONE,
            ))),
            Ok(Event::Key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))),
            Ok(Event::Key(KeyEvent::new(
                KeyCode::Enter,
                KeyModifiers::NONE,
            ))),
            Ok(Event::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE))),
        ]);
        let app = drive(
            &mut terminal,
            &mut Box::pin(input),
            agent,
            session,
            no_approvals(),
            "local".into(),
            &mut state,
        )
        .await
        .unwrap();
        assert_eq!(app.theme, ThemeName::Dark);
        assert_eq!(state.theme, ThemeName::Dark);
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Status && e.text.contains("Theme switched to dark")));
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
        session_val.push_message(Message::User("first".into()));
        session_val.push_message(Message::Assistant {
            content: Some("a".repeat(2000)),
            reasoning_content: None,
            tool_calls: vec![],
        });
        session_val.push_message(Message::User("second".into()));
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

    #[tokio::test]
    async fn attachment_indicator_tracks_pending_files_across_commands_and_edit() {
        let temp = crate::test_support::TempWorkspace::new();
        fs::write(temp.0.join("notes.txt"), "attachment body").unwrap();
        let (agent, session) = idle_agent();
        let mut app = App::new("local".into(), "bash".into());
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        let (events, _receiver) = mpsc::channel(8);
        session.lock().await.push_message(Message::User(UserPrompt {
            content: "revise".into(),
            context: Some(PromptContext {
                attachments: vec![("old.txt".into(), "original".into())],
                mentions: Vec::new(),
            }),
        }));
        let mut terminal = Terminal::new(TestBackend::new(50, 12)).unwrap();
        for (cmd, expected) in [
            ("/attach notes.txt", "1 attached: notes.txt"),
            ("/attach missing", "1 attached: notes.txt"),
            ("/help", "1 attached: notes.txt"),
            ("/edit", "1 attached: old.txt"),
            ("/clear", ""),
        ] {
            app.set_input_text(cmd);
            super::submit(&mut app, &agent, &session, &events, &mut state).await;
            terminal.draw(|frame| ui::draw(frame, &mut app)).unwrap();
            let row: String = (0..50)
                .map(|x| terminal.backend().buffer()[(x, 9)].symbol())
                .collect();
            assert_eq!(row.trim(), expected, "{cmd}");
        }
    }

    #[tokio::test]
    async fn retry_replays_snapshots_but_edit_resolves_mentions_once_after_resume() {
        use crate::test_support::{response, ScriptedProvider, TempWorkspace};

        let temp = TempWorkspace::new();
        let path = temp.0.join("sample.txt");
        fs::write(&path, "first version").unwrap();
        fs::write(temp.0.join("fixed.txt"), "explicit snapshot").unwrap();
        let logs = temp.0.join("sessions");
        let provider = Arc::new(ScriptedProvider::new(
            (0..3)
                .map(|_| {
                    response(vec![
                        CompletionDelta::AssistantText("ok".into()),
                        CompletionDelta::Finished(FinishReason::Stop),
                    ])
                })
                .collect(),
        ));
        let agent = Arc::new(Agent::new(provider.clone(), "local", 4));
        let session = Arc::new(Mutex::new(
            Session::new("", ToolRegistry::default()).with_persistence(logs.clone(), None, None),
        ));
        let mut app = App::new("local".into(), "bash".into());
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        let (events, mut receiver) = mpsc::channel(32);
        let original = "Review @sample.txt and @./sample.txt with @fixed.txt";
        for input in ["/attach fixed.txt", original, "/retry", "/edit", " again"] {
            app.paste(input);
            if let SubmitOutcome::Turn((_, task)) =
                super::submit(&mut app, &agent, &session, &events, &mut state).await
            {
                task.await.unwrap().unwrap();
                while let Ok(event) = receiver.try_recv() {
                    app.apply(event);
                }
            }
            if input == original {
                fs::write(&path, "current version").unwrap();
                fs::write(temp.0.join("fixed.txt"), "changed on disk").unwrap();
                let saved = list_sessions(&logs).unwrap().pop().unwrap();
                assert_eq!(saved.preview, original);
                let loaded = Session::load(&saved.path, ToolRegistry::default(), None).unwrap();
                app.reload_from_history(&loaded.history);
                assert_eq!(app.entries[0].text, original);
                let export = export_markdown(&temp.0, "export.md", &loaded.history).unwrap();
                let text = fs::read_to_string(export).unwrap();
                assert!(text.contains(original) && !text.contains("<attached_file"));
                *session.lock().await = loaded;
            } else if input == "/edit" {
                assert_eq!(app.input_text(), original);
                assert_eq!(
                    app.pending_attachments,
                    [("fixed.txt".into(), "explicit snapshot".into())]
                );
            }
        }
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert_eq!(requests[0].messages, requests[1].messages);
        for (index, suffix, version) in [(0, "", "first version"), (2, " again", "current version")]
        {
            let expected = format!("<attached_file path=\"fixed.txt\">\nexplicit snapshot\n</attached_file>\n\n{original}{suffix}\n\n<attached_file path=\"sample.txt\">\n{version}\n</attached_file>\n");
            assert_eq!(
                serde_json::to_value(&requests[index].messages).unwrap(),
                json!([{"role":"user","content":expected}])
            );
        }
    }

    #[tokio::test]
    async fn chat_and_writing_commands_retry_edit_undo_attach_export_and_presets() {
        let temp = crate::test_support::TempWorkspace::new();
        fs::write(temp.0.join("notes.txt"), "reference text").unwrap();

        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![
            crate::test_support::response(vec![
                CompletionDelta::AssistantText("draft 1".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            crate::test_support::response(vec![
                CompletionDelta::AssistantText("draft 2".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
            crate::test_support::response(vec![
                CompletionDelta::AssistantText("draft 3".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Arc::new(Agent::new(provider.clone(), "local", 4));
        let session = Arc::new(Mutex::new(Session::new("initial", ToolRegistry::default())));
        let mut state = test_state();
        state.workspace.root = temp.0.clone();

        let (sender, driver) =
            spawn_driver_with_state(agent, session.clone(), no_approvals(), state);

        submit(&sender, "/preset writing");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/attach notes.txt");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "write intro");
        tokio::time::sleep(Duration::from_millis(120)).await;
        submit(&sender, "/retry");
        tokio::time::sleep(Duration::from_millis(120)).await;
        submit(&sender, "/export out.md");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/edit");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(session.lock().await.history.len(), 1);
        submit(&sender, " again");
        tokio::time::sleep(Duration::from_millis(120)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.mode, AgentMode::Chat);
        assert!(app.pending_attachments.is_empty());
        let exported = fs::read_to_string(temp.0.join("out.md")).unwrap();
        assert!(exported.contains("draft 2"));

        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(matches!(
            &requests[2].messages[1],
            Message::User(prompt) if prompt.content.contains("reference text") && prompt.content.ends_with("write intro again")
        ));
        assert!(matches!(
            &requests[0].messages[1],
            Message::User(prompt) if prompt.content.contains("reference text") && prompt.content.contains("write intro")
        ));
    }

    #[tokio::test]
    async fn switching_mode_updates_default_system_prompt_but_preserves_custom_prompt() {
        use crate::config::{DEFAULT_AGENT_SYSTEM_PROMPT, DEFAULT_CHAT_SYSTEM_PROMPT};

        let (agent, _) = idle_agent();
        let session = Arc::new(Mutex::new(Session::new(
            DEFAULT_AGENT_SYSTEM_PROMPT,
            ToolRegistry::default(),
        )));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());

        submit(&sender, "/mode chat");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            session.lock().await.system_prompt(),
            Some(DEFAULT_CHAT_SYSTEM_PROMPT)
        );

        submit(&sender, "/preset writing");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/mode agent");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            session.lock().await.system_prompt(),
            Some(DEFAULT_AGENT_SYSTEM_PROMPT)
        );

        submit(&sender, "/system Custom writer persona");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/mode chat");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            session.lock().await.system_prompt(),
            Some("Custom writer persona")
        );

        send_key(&sender, KeyCode::Esc);
        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.mode, AgentMode::Chat);
    }

    #[tokio::test]
    async fn resume_reuses_active_shell_so_sandbox_changes_apply_to_resumed_tools() {
        let temp = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");

        let mut saved = Session::new("sys", ToolRegistry::default())
            .with_mode(AgentMode::Agent)
            .with_persistence(
                sessions_dir.clone(),
                Some(temp.0.clone()),
                Some("local".into()),
            );
        saved.push_message(Message::User("saved prompt".into()));
        saved.push_message(Message::Assistant {
            content: Some("saved reply".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });

        let (agent, _) = idle_agent();
        let ws_cfg = WorkspaceConfig {
            root: temp.0.clone(),
            ..WorkspaceConfig::default()
        };
        let (initial_tools, initial_shell) = crate::cli::registered_tools(&ws_cfg).unwrap();
        let session = Arc::new(Mutex::new(Session::new("sys", initial_tools)));
        let state = TuiState {
            workspace: ws_cfg,
            theme: ThemeName::Default,
            presets: crate::config::builtin_presets(),
            sessions_dir: Some(sessions_dir),
            shell: Some(initial_shell.clone()),
        };

        let (sender, driver) =
            spawn_driver_with_state(agent, session.clone(), no_approvals(), state);
        submit(&sender, "/resume");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/sandbox read-only");
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.sandbox_mode, SandboxMode::ReadOnly);
        assert_eq!(initial_shell.sandbox_mode(), SandboxMode::ReadOnly);

        let editor = session
            .lock()
            .await
            .tools
            .get("str_replace_editor")
            .unwrap()
            .clone();
        let (out_tx, _) = mpsc::channel(1);
        let res = editor
            .execute(
                json!({"command":"create","path":"blocked.txt","file_text":"hi"}),
                ToolContext::new(CancellationToken::new(), out_tx),
            )
            .await;
        assert!(matches!(res, Err(ToolError::ApprovalRequired { .. })));
        assert!(!temp.0.join("blocked.txt").exists());
    }

    #[tokio::test]
    async fn compact_command_runs_asynchronously_and_can_be_cancelled_with_ctrl_c() {
        let (started_tx, mut started_rx) = mpsc::unbounded_channel();
        let provider = Arc::new(PendingTurn {
            started: started_tx,
        });
        let agent = Arc::new(Agent::new(provider, "local", 4).with_context_window(16_000));
        let mut session_val = Session::new("sys", ToolRegistry::default());
        session_val.push_message(Message::User("first".into()));
        session_val.push_message(Message::Assistant {
            content: Some("a".repeat(2000)),
            reasoning_content: None,
            tool_calls: vec![],
        });
        session_val.push_message(Message::User("second".into()));
        session_val.push_message(Message::Assistant {
            content: Some("ok".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        let session = Arc::new(Mutex::new(session_val));
        let (sender, driver) = spawn_driver(agent, session, no_approvals());

        submit(&sender, "/compact");
        tokio::time::timeout(Duration::from_secs(2), started_rx.recv())
            .await
            .unwrap()
            .unwrap();
        sender
            .send(Ok(Event::Key(KeyEvent::new(
                KeyCode::Char('c'),
                KeyModifiers::CONTROL,
            ))))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;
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
            .any(|e| e.text.contains("Turn cancelled")));
    }

    #[tokio::test]
    async fn drive_surfaces_unavailable_persistence_warning_on_startup() {
        let (agent, _) = idle_agent();
        let session = Arc::new(Mutex::new(
            Session::new("sys", ToolRegistry::default())
                .with_persistence_unavailable("cannot determine sessions directory"),
        ));
        let (sender, driver) = spawn_driver(agent, session, no_approvals());
        tokio::time::sleep(Duration::from_millis(60)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app.persistence_failed);
        assert!(app.entries.iter().any(|entry| {
            entry.kind == EntryKind::Warning
                && entry.text.contains("cannot determine sessions directory")
        }));
    }

    #[tokio::test]
    async fn tui_turn_and_commands_surface_persistence_failures_and_clear_resets_flag() {
        let temp = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session_val = Session::new("sys", ToolRegistry::default())
            .with_mode(AgentMode::Agent)
            .with_persistence(
                sessions_dir.clone(),
                Some(temp.0.clone()),
                Some("local".into()),
            );
        session_val.push_message(Message::User("first".into()));
        let log_path = session_val.log_path().unwrap().to_path_buf();
        std::fs::remove_file(&log_path).unwrap();
        std::fs::create_dir(&log_path).unwrap();

        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![
            crate::test_support::response(vec![
                CompletionDelta::AssistantText("still works".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Arc::new(Agent::new(provider, "local", 2));
        let session = Arc::new(Mutex::new(session_val));
        let (sender, driver) = spawn_driver(agent, session.clone(), no_approvals());

        submit(&sender, "second");
        tokio::time::sleep(Duration::from_millis(120)).await;
        submit(&sender, "/system updated");
        tokio::time::sleep(Duration::from_millis(80)).await;
        submit(&sender, "/mode chat");
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app.persistence_failed);
        assert!(app.entries.iter().any(|entry| {
            entry.kind == EntryKind::Warning && entry.text.contains("Session persistence failed")
        }));
        assert_eq!(session.lock().await.system_prompt(), Some("updated"));

        let (agent2, _) = idle_agent();
        let (sender2, driver2) = spawn_driver(agent2, session.clone(), no_approvals());
        submit(&sender2, "/undo");
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_key(&sender2, KeyCode::Esc);
        let app2 = tokio::time::timeout(Duration::from_secs(3), driver2)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app2.persistence_failed);

        let (agent3, _) = idle_agent();
        let (sender3, driver3) = spawn_driver(agent3, session, no_approvals());
        submit(&sender3, "/clear");
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_key(&sender3, KeyCode::Esc);
        let app3 = tokio::time::timeout(Duration::from_secs(3), driver3)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(!app3.persistence_failed);
    }

    #[tokio::test]
    async fn empty_state_prefers_current_workspace_sessions_and_refreshes_on_clear() {
        let temp = crate::test_support::TempWorkspace::new();
        let other = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");

        let mut other_session = Session::new("sys", ToolRegistry::default());
        other_session.push_message(Message::User("other workspace task".into()));
        other_session
            .save_as(
                &sessions_dir,
                "other-ws",
                Some(&other.0),
                Some("local"),
                false,
            )
            .unwrap();

        let mut ws_session = Session::new("sys", ToolRegistry::default());
        ws_session.push_message(Message::User("current workspace task".into()));
        ws_session
            .save_as(
                &sessions_dir,
                "ws-task",
                Some(&temp.0),
                Some("local"),
                false,
            )
            .unwrap();

        let (agent, session) = idle_agent();
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        state.sessions_dir = Some(sessions_dir.clone());
        let (sender, driver) =
            spawn_driver_with_state(agent, session.clone(), no_approvals(), state);
        tokio::time::sleep(Duration::from_millis(60)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.workspace_root.as_deref(), Some(temp.0.as_path()));
        assert_eq!(app.recent_sessions.len(), 1);
        assert_eq!(app.recent_sessions[0].preview, "current workspace task");
        assert_eq!(app.saved_sessions.len(), 2);

        // Running /clear refreshes recent_sessions so newly persisted turns appear immediately.
        let mut live_session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        live_session.push_message(Message::User("just finished task".into()));
        let (agent2, _) = idle_agent();
        let mut state2 = test_state();
        state2.workspace.root = temp.0.clone();
        state2.sessions_dir = Some(sessions_dir);
        let (sender2, driver2) = spawn_driver_with_state(
            agent2,
            Arc::new(Mutex::new(live_session)),
            no_approvals(),
            state2,
        );
        submit(&sender2, "/clear");
        tokio::time::sleep(Duration::from_millis(60)).await;
        send_key(&sender2, KeyCode::Esc);

        let app2 = tokio::time::timeout(Duration::from_secs(3), driver2)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app2.entries.is_empty());
        assert_eq!(app2.recent_sessions.len(), 2);
        assert!(app2
            .recent_sessions
            .iter()
            .any(|s| s.preview == "just finished task" && s.is_latest));
    }

    #[tokio::test]
    async fn tui_save_force_clear_and_resume_manage_session_name() {
        let temp = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");

        let mut existing = Session::new("sys", ToolRegistry::default());
        existing.push_message(Message::User("old chat".into()));
        existing
            .save_as(&sessions_dir, "target", Some(&temp.0), Some("local"), false)
            .unwrap();

        let mut live = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        live.push_message(Message::User("new chat".into()));
        let session = Arc::new(Mutex::new(live));
        let (agent, _) = idle_agent();
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        state.sessions_dir = Some(sessions_dir.clone());

        let (sender, driver) =
            spawn_driver_with_state(agent, session.clone(), no_approvals(), state);
        // Without --force, refuses to overwrite existing session.
        submit(&sender, "/save target");
        tokio::time::sleep(Duration::from_millis(60)).await;
        // With --force, saves and binds the session name.
        submit(&sender, "/save --force target");
        tokio::time::sleep(Duration::from_millis(60)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.session_name.as_deref(), Some("target"));
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Error && e.text.contains("already exists")));
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Status && e.text.contains("Saved session as 'target'")));
        assert!(!sessions_dir.join("latest.jsonl").exists());

        // /clear detaches session_name, and /resume target restores it.
        let (agent2, _) = idle_agent();
        let mut state2 = test_state();
        state2.workspace.root = temp.0.clone();
        state2.sessions_dir = Some(sessions_dir);
        let (sender2, driver2) = spawn_driver_with_state(agent2, session, no_approvals(), state2);
        submit(&sender2, "/clear");
        tokio::time::sleep(Duration::from_millis(60)).await;
        submit(&sender2, "/resume target");
        tokio::time::sleep(Duration::from_millis(60)).await;
        send_key(&sender2, KeyCode::Esc);

        let app2 = tokio::time::timeout(Duration::from_secs(3), driver2)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app2.session_name.as_deref(), Some("target"));
        assert!(app2
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Status && e.text.contains("Resumed target")));
    }

    #[tokio::test]
    async fn tui_resume_arrow_selection_opens_chosen_session_instead_of_latest() {
        let temp = crate::test_support::TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");

        let mut named = Session::new("sys", ToolRegistry::default()).with_mode(AgentMode::Chat);
        named.push_message(Message::User("named session chat".into()));
        named
            .save_as(&sessions_dir, "target", Some(&temp.0), Some("local"), false)
            .unwrap();

        let mut rolling = Session::new("sys", ToolRegistry::default())
            .with_mode(AgentMode::Chat)
            .with_persistence(
                sessions_dir.clone(),
                Some(temp.0.clone()),
                Some("local".into()),
            );
        rolling.push_message(Message::User("latest session chat".into()));

        let session = Arc::new(Mutex::new(Session::new("sys", ToolRegistry::default())));
        let (agent, _) = idle_agent();
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        state.sessions_dir = Some(sessions_dir);

        let (sender, driver) = spawn_driver_with_state(agent, session, no_approvals(), state);
        for character in "/resume ".chars() {
            send_key(&sender, KeyCode::Char(character));
        }
        send_key(&sender, KeyCode::Down);
        send_key(&sender, KeyCode::Enter);
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(app.session_name.as_deref(), Some("target"));
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Status && e.text.contains("Resumed target")));
    }

    #[tokio::test]
    async fn retry_reruns_cancelled_and_failed_turns_with_original_snapshots() {
        let temp = crate::test_support::TempWorkspace::new();
        let file = temp.0.join("fixed.txt");
        fs::write(&file, "snapshot").unwrap();

        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![
            crate::test_support::response(vec![CompletionDelta::AssistantText("partial".into())]),
            crate::test_support::response(vec![
                CompletionDelta::AssistantText("recovered".into()),
                CompletionDelta::Finished(FinishReason::Stop),
            ]),
        ]));
        let agent = Arc::new(Agent::new(provider.clone(), "local", 2));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let mut app = App::new("local".into(), "bash".into());
        let mut state = test_state();
        state.workspace.root = temp.0.clone();
        let (events, mut receiver) = mpsc::channel(32);

        // On an empty session, /retry still reports nothing to retry.
        app.paste("/retry");
        assert!(matches!(
            super::submit(&mut app, &agent, &session, &events, &mut state).await,
            SubmitOutcome::None
        ));
        assert_eq!(
            app.notice.as_ref().map(|(msg, _)| msg.as_str()),
            Some("Nothing to retry")
        );

        app.paste("/attach fixed.txt");
        assert!(matches!(
            super::submit(&mut app, &agent, &session, &events, &mut state).await,
            SubmitOutcome::None
        ));

        app.paste("check this");
        let SubmitOutcome::Turn((_, first_task)) =
            super::submit(&mut app, &agent, &session, &events, &mut state).await
        else {
            panic!("expected Turn for initial prompt");
        };
        assert!(first_task.await.unwrap().is_err());
        while let Ok(event) = receiver.try_recv() {
            app.apply(event);
        }
        assert!(matches!(
            session.lock().await.history.last(),
            Some(Message::User(_))
        ));
        assert!(app.entries.iter().any(|e| e.kind == EntryKind::Error));

        // Modifying the attached file on disk must not affect /retry's saved snapshot.
        fs::write(&file, "changed").unwrap();
        app.paste("/retry");
        let SubmitOutcome::Turn((_, retry_task)) =
            super::submit(&mut app, &agent, &session, &events, &mut state).await
        else {
            panic!("expected Turn for /retry");
        };
        assert_eq!(retry_task.await.unwrap().unwrap(), TurnOutcome::Completed);
        while let Ok(event) = receiver.try_recv() {
            app.apply(event);
        }

        assert!(!app.entries.iter().any(|e| e.kind == EntryKind::Error));
        assert!(app
            .entries
            .iter()
            .any(|e| e.kind == EntryKind::Assistant && e.text == "recovered"));
        assert!(!app.entries.iter().any(|e| e.text.contains("partial")));
        assert!(matches!(
            session.lock().await.history.last(),
            Some(Message::Assistant { content: Some(text), .. }) if text == "recovered"
        ));

        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].messages, requests[1].messages);
        let expected =
            "<attached_file path=\"fixed.txt\">\nsnapshot\n</attached_file>\n\ncheck this";
        assert_eq!(
            serde_json::to_value(&requests[1].messages).unwrap(),
            json!([{"role":"user","content":expected}])
        );
    }

    #[tokio::test]
    async fn ignores_stale_or_inactive_approval_requests() {
        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![]));
        let agent = Arc::new(Agent::new(provider, "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (approver, approvals) = mpsc::unbounded_channel();
        let (sender, driver) = spawn_driver(agent, session, approvals);

        let make_prompt = || ApprovalPrompt {
            call: crate::llm::ToolCall::new("c1".into(), "bash".into(), "{}".into()),
            kind: crate::agent::runtime::ApprovalKind::PreCall,
            summary: "echo hi".into(),
            detail: None,
            session_pattern: "bash:echo hi".into(),
        };

        // Pre-dropped oneshot receiver (cancelled turn) and open request while idle must both be ignored.
        let (stale_tx, stale_rx) = oneshot::channel();
        drop(stale_rx);
        approver.send((make_prompt(), stale_tx)).unwrap();
        let (idle_tx, _idle_rx) = oneshot::channel();
        approver.send((make_prompt(), idle_tx)).unwrap();

        tokio::time::sleep(Duration::from_millis(80)).await;
        // If a zombie modal had opened, Esc would only deny it instead of quitting immediately.
        send_key(&sender, KeyCode::Esc);

        let app = tokio::time::timeout(Duration::from_secs(3), driver)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(app.approval.is_none());
    }

    #[tokio::test]
    async fn drive_exits_without_deadlock_when_events_channel_fills() {
        let mut deltas = vec![CompletionDelta::AssistantText("x".into()); 128];
        deltas.push(CompletionDelta::Finished(FinishReason::Stop));
        let provider = Arc::new(crate::test_support::ScriptedProvider::new(vec![
            crate::test_support::response(deltas),
        ]));
        let agent = Arc::new(Agent::new(provider.clone(), "local", 4));
        let session = Arc::new(Mutex::new(Session::new("", ToolRegistry::default())));
        let (sender, driver) = spawn_driver(agent, session, no_approvals());

        submit(&sender, "flood");
        let wait_start = tokio::time::Instant::now();
        while provider.requests.lock().unwrap().is_empty() {
            assert!(
                wait_start.elapsed() < Duration::from_secs(3),
                "timed out waiting for turn request"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Closing input breaks out of drive() while the turn floods the 64-slot events channel.
        drop(sender);

        let result = tokio::time::timeout(Duration::from_secs(5), driver)
            .await
            .expect("drive deadlocked waiting on turn with full events channel")
            .expect("driver task panicked");
        assert!(result.is_err());
    }
}
