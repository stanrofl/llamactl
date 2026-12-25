use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::text::Line;

use super::input::Input;
use super::search::Search;
use super::selection::Selection;
use crate::agent::events::{describe_call, AgentEvent};
use crate::agent::runtime::{ApprovalDecision, ApprovalPrompt};
use crate::agent::session::SessionSummary;
use crate::config::{AgentMode, SandboxMode, ThemeName};
use crate::llm::Message;
use crate::tools::OutputStream;

const MAX_ENTRIES: usize = 512;
const MAX_TRANSCRIPT_BYTES: usize = 256 * 1024;
const MAX_ENTRY_BYTES: usize = 4096;
const MAX_PROSE_ENTRY_BYTES: usize = 64 * 1024;
const MAX_INPUT_BYTES: usize = 64 * 1024;
const MAX_CALL_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_INPUT_HISTORY: usize = 200;
const CLIPPED_OUTPUT: &str = "[... output clipped; latest output below ...]";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionItem {
    pub replace_prefix: String,
    pub insertion: String,
    pub description: String,
}

pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/help", "Show available commands and shortcuts"),
    ("/mode", "Show or switch mode: /mode [agent|chat]"),
    ("/preset", "Show or apply a preset: /preset [name]"),
    ("/system", "Show or set system prompt: /system [text]"),
    ("/retry", "Regenerate the last assistant response"),
    ("/edit", "Edit the last user prompt and rerun"),
    ("/undo", "Remove the last user turn from history"),
    (
        "/attach",
        "Attach a workspace file to context: /attach <path>",
    ),
    ("/export", "Export conversation as Markdown: /export <path>"),
    ("/copy", "Copy last reply (or '/copy code') to clipboard"),
    ("/thinking", "Toggle collapsed thinking blocks (Ctrl+T)"),
    ("/mouse", "Toggle native terminal selection (F2)"),
    ("/save", "Save session under a name: /save [--force] <name>"),
    ("/sessions", "List recent saved sessions"),
    ("/resume", "Resume a saved session: /resume [name|latest]"),
    ("/compact", "Summarize older turns in memory"),
    ("/model", "Show or switch model: /model [name]"),
    (
        "/sandbox",
        "Show or switch sandbox: /sandbox [read-only|workspace-write|off]",
    ),
    ("/theme", "Open theme picker or switch theme: /theme [name]"),
    ("/clear", "Clear conversation and start a fresh turn"),
    ("/quit", "Exit Cypher"),
];

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    None,
    /// The input is ready to send; the caller takes it with `take_input`.
    Submit,
    /// Answers the pending approval request.
    Answer(ApprovalDecision),
    ToggleMouse,
    SetTheme(ThemeName),
    Cancel,
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    User,
    Assistant,
    Thinking,
    Tool,
    ToolResult,
    Diff,
    Stdout,
    Stderr,
    Status,
    Warning,
    TurnFooter,
    Error,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolState {
    Running,
    Succeeded,
    Failed,
}

#[derive(Clone, Copy)]
pub(super) struct ToolSection {
    pub id: usize,
    pub collapsed: bool,
}

#[derive(Clone, Copy)]
pub(super) struct EntryHeight {
    pub width: u16,
    pub prev_kind: Option<EntryKind>,
    pub compact: bool,
    pub live: bool,
    pub rows: usize,
}

pub struct Entry {
    pub kind: EntryKind,
    pub text: String,
    pub tool_state: Option<ToolState>,
    pub duration_ms: Option<u64>,
    pub(super) section: Option<ToolSection>,
    pub(super) height: Option<EntryHeight>,
}

impl Entry {
    fn new(kind: EntryKind, text: String) -> Self {
        Self {
            kind,
            text,
            tool_state: None,
            duration_ms: None,
            section: None,
            height: None,
        }
    }

    fn tool(text: String, state: ToolState) -> Self {
        Self {
            tool_state: Some(state),
            ..Self::new(EntryKind::Tool, text)
        }
    }

    fn text_mut(&mut self) -> &mut String {
        self.height = None;
        &mut self.text
    }
}

#[derive(Clone, Copy)]
pub(super) struct ScrollAnchor {
    pub entry: usize,
    pub row: usize,
    pub scroll: usize,
    pub height: usize,
    pub width: u16,
    pub new_lines: usize,
}

#[derive(Default)]
pub(super) struct ApprovalView {
    pub rows: Vec<Line<'static>>,
    pub width: u16,
    pub theme: Option<ThemeName>,
    pub offset: usize,
    pub page: usize,
}

impl ApprovalView {
    pub fn max_offset(&self) -> usize {
        self.rows.len().saturating_sub(self.page)
    }
}

pub struct App {
    pub mode: AgentMode,
    pub model: String,
    pub shell: String,
    pub sandbox_mode: SandboxMode,
    pub theme: ThemeName,
    pub workspace_root: Option<PathBuf>,
    pub session_name: Option<String>,
    pub saved_sessions: Vec<SessionSummary>,
    pub recent_sessions: Vec<SessionSummary>,
    pub persistence_failed: bool,
    pub context_window: usize,
    pub current_tokens: usize,
    pub thinking_collapsed: bool,
    pub tools_collapsed: bool,
    pub(super) focused_tool: Option<usize>,
    pub(super) reveal_tool: Option<usize>,
    pub(super) theme_picker: Option<usize>,
    accepted_theme_preview: Option<ThemeName>,
    next_tool_id: usize,
    pub mouse_capture: bool,
    pub(super) selection: Selection,
    pub(super) search: Option<Search>,
    pub(super) notice: Option<(String, Instant)>,
    pub entries: VecDeque<Entry>,
    pub(super) input: Input,
    pub(super) pending_attachments: Vec<(String, String)>,
    pub active: bool,
    pub approval: Option<ApprovalPrompt>,
    pub(super) approval_view: ApprovalView,
    pub scroll: usize,
    pub(super) transcript_height: usize,
    pub(super) anchor: Option<ScrollAnchor>,
    pub workspace_files: Vec<String>,
    pub completion_index: usize,
    completions_dismissed: bool,
    pub spinner_frame: usize,
    pub last_tok_per_sec: Option<f64>,
    pub last_ttft_ms: Option<u64>,
    turn_started: Option<Instant>,
    first_token_at: Option<Instant>,
    streamed_chars: usize,
    active_tool_started: Option<Instant>,
    active_tool_label: Option<String>,
    background_label: Option<String>,
    turn_tools: usize,
    input_history: Vec<String>,
    history_cursor: Option<usize>,
    history_draft: String,
    shell_active: bool,
    bytes: usize,
    call_output: usize,
    tail: Option<usize>,
    streamed: bool,
}

impl App {
    pub fn new(model: String, shell: String) -> Self {
        Self {
            mode: AgentMode::Agent,
            model,
            shell,
            sandbox_mode: SandboxMode::WorkspaceWrite,
            theme: ThemeName::Default,
            workspace_root: None,
            session_name: None,
            saved_sessions: Vec::new(),
            recent_sessions: Vec::new(),
            persistence_failed: false,
            context_window: 0,
            current_tokens: 0,
            thinking_collapsed: true,
            tools_collapsed: true,
            focused_tool: None,
            reveal_tool: None,
            theme_picker: None,
            accepted_theme_preview: None,
            next_tool_id: 0,
            mouse_capture: true,
            selection: Selection::default(),
            search: None,
            notice: None,
            entries: VecDeque::new(),
            input: Input::new(),
            pending_attachments: Vec::new(),
            active: false,
            approval: None,
            approval_view: ApprovalView::default(),
            scroll: 0,
            transcript_height: 1,
            anchor: None,
            workspace_files: Vec::new(),
            completion_index: 0,
            completions_dismissed: false,
            spinner_frame: 0,
            last_tok_per_sec: None,
            last_ttft_ms: None,
            turn_started: None,
            first_token_at: None,
            streamed_chars: 0,
            active_tool_started: None,
            active_tool_label: None,
            background_label: None,
            turn_tools: 0,
            input_history: Vec::new(),
            history_cursor: None,
            history_draft: String::new(),
            shell_active: false,
            bytes: 0,
            call_output: 0,
            tail: None,
            streamed: false,
        }
    }

    pub fn with_mode(mut self, mode: AgentMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn with_context_window(mut self, context_window: usize) -> Self {
        self.context_window = context_window;
        self
    }

    pub fn with_sandbox_mode(mut self, mode: SandboxMode) -> Self {
        self.sandbox_mode = mode;
        self
    }

    pub fn with_theme(mut self, theme: ThemeName) -> Self {
        self.theme = theme;
        self
    }

    pub fn open_theme_picker(&mut self) {
        self.selection.cancel();
        self.leave_tools();
        self.search = None;
        self.accepted_theme_preview = None;
        self.theme_picker = Some(
            ThemeName::ALL
                .iter()
                .position(|&t| t == self.theme)
                .unwrap_or(0),
        );
    }

    pub fn preview_theme(&self) -> Option<ThemeName> {
        if self.approval.is_some() || self.focused_tool.is_some() || self.search.is_some() {
            return None;
        }
        if let Some(idx) = self.theme_picker {
            return ThemeName::ALL.get(idx).copied();
        }
        if let Some(theme) = self.accepted_theme_preview {
            let matches_input = self
                .input_text()
                .trim()
                .strip_prefix("/theme ")
                .and_then(|arg| ThemeName::parse(arg).ok())
                == Some(theme);
            return matches_input.then_some(theme);
        }
        let completions = self.completions();
        if completions.is_empty() {
            return None;
        }
        let idx = self.completion_index.min(completions.len() - 1);
        completions[idx]
            .insertion
            .strip_prefix("/theme ")
            .and_then(|name| ThemeName::parse(name).ok())
    }

    pub fn effective_theme(&self) -> ThemeName {
        self.preview_theme().unwrap_or(self.theme)
    }

    pub fn reload_from_history(&mut self, history: &[Message]) {
        self.leave_tools();
        self.search = None;
        self.theme_picker = None;
        self.entries.clear();
        self.bytes = 0;
        self.follow();
        self.load_history(history);
    }

    pub fn load_history(&mut self, history: &[Message]) {
        let mut messages = history.iter().peekable();
        while let Some(message) = messages.next() {
            match message {
                Message::System { .. } => {}
                Message::User(prompt) => self.push(EntryKind::User, prompt.content.clone()),
                Message::Assistant {
                    content,
                    tool_calls,
                    ..
                } => {
                    if let Some(text) = content.as_deref().filter(|s| !s.is_empty()) {
                        self.push(EntryKind::Assistant, text.to_owned());
                    }
                    for call in tool_calls {
                        // A single assistant message can contain several sequential calls.
                        let result = messages.next_if(|next| {
                            matches!(next, Message::Tool { tool_call_id, .. } if tool_call_id == &call.id)
                        });
                        let failed = matches!(result, Some(Message::Tool { content, .. }) if content.starts_with("Error:"));
                        let state = if failed {
                            ToolState::Failed
                        } else {
                            ToolState::Succeeded
                        };
                        self.push_entry(Entry::tool(describe_call(call), state));
                        if let Some(Message::Tool { content, .. }) = result {
                            self.load_tool_result(content);
                        }
                    }
                }
                Message::Tool { content, .. } => self.load_tool_result(content),
            }
        }
    }

    fn load_tool_result(&mut self, content: &str) {
        let kind = if content.starts_with("Error:") {
            EntryKind::Error
        } else {
            EntryKind::ToolResult
        };
        self.push(kind, content.to_owned());
    }

    pub fn set_input_text(&mut self, text: &str) {
        self.input.set_text(text);
        self.reset_completions();
    }

    pub fn refresh_workspace_files(&mut self, root: &Path) {
        self.workspace_files = crate::tools::search::collect_workspace_files(root, 2000);
    }

    fn reset_completions(&mut self) {
        self.completions_dismissed = false;
        self.accepted_theme_preview = None;
        let text = self.input_text();
        self.completion_index = if text == "/theme " {
            ThemeName::ALL
                .iter()
                .position(|&t| t == self.theme)
                .unwrap_or(0)
        } else if text.starts_with("/resume ") {
            let completions = self.completions();
            completions
                .iter()
                .position(|item| item.insertion == text)
                .or_else(|| {
                    completions
                        .iter()
                        .position(|item| item.insertion.eq_ignore_ascii_case(&text))
                })
                .unwrap_or(0)
        } else {
            0
        };
    }

    pub fn completions(&self) -> Vec<CompletionItem> {
        if self.completions_dismissed
            || self.approval.is_some()
            || self.focused_tool.is_some()
            || self.search.is_some()
            || self.theme_picker.is_some()
        {
            return Vec::new();
        }
        let text = self.input_text();
        if text.starts_with('/') && !text.contains('\n') && !text.contains(' ') {
            return SLASH_COMMANDS
                .iter()
                .filter(|(cmd, _)| cmd.starts_with(&text))
                .map(|(cmd, desc)| CompletionItem {
                    replace_prefix: text.clone(),
                    insertion: (*cmd).to_owned(),
                    description: (*desc).to_owned(),
                })
                .collect();
        }
        if let Some(prefix) = text
            .strip_prefix("/theme ")
            .filter(|rest| !rest.contains('\n') && !rest.contains(' '))
        {
            let query = prefix.to_ascii_lowercase();
            return ThemeName::ALL
                .iter()
                .filter(|t| query.is_empty() || t.as_str().contains(&query))
                .map(|t| CompletionItem {
                    replace_prefix: text.clone(),
                    insertion: format!("/theme {}", t.as_str()),
                    description: if *t == self.theme {
                        format!("{} (active)", t.description())
                    } else {
                        t.description().to_owned()
                    },
                })
                .collect();
        }
        if let Some(prefix) = text
            .strip_prefix("/resume ")
            .filter(|rest| !rest.contains('\n') && !rest.contains(' '))
        {
            let query = prefix.to_ascii_lowercase();
            return self
                .saved_sessions
                .iter()
                .filter(|s| query.is_empty() || s.id.to_ascii_lowercase().contains(&query))
                .map(|s| {
                    let preview = if s.preview.is_empty() {
                        "(empty)"
                    } else {
                        s.preview.as_str()
                    };
                    let description = if s.is_latest {
                        format!("(unsaved) {preview}")
                    } else {
                        preview.to_owned()
                    };
                    CompletionItem {
                        replace_prefix: text.clone(),
                        insertion: format!("/resume {}", s.id),
                        description,
                    }
                })
                .collect();
        }
        if self.mode == AgentMode::Agent {
            if let Some(token) = at_token_at_cursor(&self.input) {
                let query = token[1..].to_ascii_lowercase();
                return self
                    .workspace_files
                    .iter()
                    .filter(|path| query.is_empty() || path.to_ascii_lowercase().contains(&query))
                    .map(|path| CompletionItem {
                        replace_prefix: token.clone(),
                        insertion: format!("@{path}"),
                        description: "workspace file".to_owned(),
                    })
                    .collect();
            }
        }
        Vec::new()
    }

    pub fn toggle_thinking(&mut self) {
        self.thinking_collapsed = !self.thinking_collapsed;
        for entry in &mut self.entries {
            if entry.kind == EntryKind::Thinking {
                entry.height = None;
            }
        }
        self.notify(if self.thinking_collapsed {
            "Thinking blocks collapsed".into()
        } else {
            "Thinking blocks expanded".into()
        });
    }

    pub fn toggle_tools_collapsed(&mut self) {
        self.tools_collapsed = !self.tools_collapsed;
        for entry in &mut self.entries {
            if let Some(section) = &mut entry.section {
                section.collapsed = self.tools_collapsed;
            }
        }
        self.reveal_tool = self.focused_tool;
        self.notify(if self.tools_collapsed {
            "Tool output collapsed".into()
        } else {
            "Tool output expanded".into()
        });
    }

    pub(super) fn toggle_tool(&mut self, id: usize) {
        let Some(section) = self
            .entries
            .iter_mut()
            .filter_map(|entry| entry.section.as_mut())
            .find(|section| section.id == id)
        else {
            self.notify("Tool no longer in transcript".into());
            return;
        };
        section.collapsed = !section.collapsed;
        if self.focused_tool.is_some() {
            self.focused_tool = Some(id);
        }
        self.reveal_tool = Some(id);
    }

    fn leave_tools(&mut self) {
        self.focused_tool = None;
        self.reveal_tool = None;
    }

    fn focus_tool(&mut self, next: bool) {
        let mut ids = self
            .entries
            .iter()
            .filter_map(|entry| entry.section.map(|s| s.id));
        let target = match self.focused_tool {
            None => self
                .selection
                .last_visible_tool()
                .filter(|id| ids.clone().any(|current| current == *id))
                .or_else(|| ids.next_back()),
            Some(current) if next => ids.clone().find(|&id| id > current).or_else(|| ids.next()),
            Some(current) => ids
                .clone()
                .rfind(|&id| id < current)
                .or_else(|| ids.next_back()),
        };
        if target.is_none() {
            self.notify("No tools in transcript".into());
        }
        self.focused_tool = target;
        self.reveal_tool = target;
    }

    pub fn advance_spinner(&mut self) {
        self.spinner_frame = self.spinner_frame.wrapping_add(1);
    }

    pub fn invalidate_last_height(&mut self) {
        if let Some(last) = self.entries.back_mut() {
            last.height = None;
        }
    }

    pub fn active_activity_label(&self) -> Option<String> {
        if !self.active {
            return None;
        }
        let elapsed = self
            .turn_started
            .map(|started| format!("{:.1}s", started.elapsed().as_secs_f64()))
            .unwrap_or_else(|| "0.0s".to_owned());
        if let Some(label) = self.background_label.as_deref() {
            return Some(format!("{label} ({elapsed})"));
        }
        if let Some(tool) = self.active_tool_label.as_deref() {
            return Some(format!("Running {tool} ({elapsed})"));
        }
        match self.entries.back().map(|e| e.kind) {
            Some(EntryKind::Thinking) => Some(format!("Thinking… ({elapsed})")),
            Some(EntryKind::Assistant) => {
                if let Some(tps) = self.live_tok_per_sec() {
                    Some(format!("Responding… ({elapsed} · {tps:.1} tok/s)"))
                } else {
                    Some(format!("Responding… ({elapsed})"))
                }
            }
            _ => Some(format!("Working… ({elapsed})")),
        }
    }

    pub(super) fn notify(&mut self, text: String) {
        self.notice = Some((text, Instant::now()));
    }

    pub fn live_tok_per_sec(&self) -> Option<f64> {
        if let (Some(first), true) = (self.first_token_at, self.active && self.streamed_chars > 0) {
            let elapsed = first.elapsed().as_secs_f64();
            if elapsed >= 0.25 {
                let est_tokens = self.streamed_chars as f64 / 3.5;
                return Some(est_tokens / elapsed);
            }
        }
        self.last_tok_per_sec
    }

    pub fn input_text(&self) -> String {
        self.input.text().to_owned()
    }

    pub fn scroll_up(&mut self, lines: usize) {
        self.selection.cancel();
        if self.approval.is_some() {
            self.approval_view.offset = self.approval_view.offset.saturating_sub(lines);
            return;
        }
        self.scroll = self.scroll.saturating_add(lines);
    }

    pub fn scroll_down(&mut self, lines: usize) {
        self.selection.cancel();
        if self.approval.is_some() {
            let view = &mut self.approval_view;
            view.offset = view.offset.saturating_add(lines).min(view.max_offset());
            return;
        }
        self.scroll = self.scroll.saturating_sub(lines);
    }

    fn follow(&mut self) {
        self.scroll = 0;
        self.anchor = None;
    }

    fn removed_entry(&mut self, index: usize) {
        if let Some(search) = &mut self.search {
            search.invalidated = true;
        }
        if let Some(anchor) = &mut self.anchor {
            if index < anchor.entry {
                anchor.entry -= 1;
            } else if index == anchor.entry {
                anchor.row = 0;
            }
        }
    }

    pub fn begin_turn(&mut self, prompt: String) {
        self.active = true;
        self.follow();
        self.completion_index = 0;
        self.spinner_frame = 0;
        self.turn_started = Some(Instant::now());
        self.first_token_at = None;
        self.streamed_chars = 0;
        self.active_tool_started = None;
        self.active_tool_label = None;
        self.background_label = None;
        self.turn_tools = 0;
        self.push(EntryKind::User, prompt);
    }

    pub fn begin_background_task(&mut self, label: impl Into<String>) {
        self.active = true;
        self.follow();
        self.completion_index = 0;
        self.spinner_frame = 0;
        self.turn_started = Some(Instant::now());
        self.first_token_at = None;
        self.streamed_chars = 0;
        self.active_tool_started = None;
        self.active_tool_label = None;
        self.background_label = Some(label.into());
        self.turn_tools = 0;
    }

    /// Shows the approval modal for `prompt`.
    pub fn request_approval(&mut self, mut prompt: ApprovalPrompt) {
        self.selection.cancel();
        self.theme_picker = None;
        prompt.summary = display_inline_text(&prompt.summary);
        prompt.session_pattern = display_inline_text(&prompt.session_pattern);
        prompt.detail = prompt.detail.map(display_text);
        self.approval = Some(prompt);
        self.approval_view = ApprovalView::default();
    }

    pub fn key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        self.selection.cancel();
        if key.code == KeyCode::F(2) {
            return Action::ToggleMouse;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            return if self.active {
                Action::Cancel
            } else if self.search.take().is_some() || self.theme_picker.take().is_some() {
                Action::None
            } else if !self.input.is_empty() {
                self.clear_input();
                Action::None
            } else {
                Action::Quit
            };
        }
        if self.approval.is_some() {
            let plain = !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
            match key.code {
                KeyCode::Up => self.scroll_up(1),
                KeyCode::Down => self.scroll_down(1),
                KeyCode::PageUp => self.scroll_up(self.approval_view.page),
                KeyCode::PageDown => self.scroll_down(self.approval_view.page),
                KeyCode::Home => self.approval_view.offset = 0,
                KeyCode::End => self.approval_view.offset = self.approval_view.max_offset(),
                KeyCode::Char('y' | 'Y') if plain => {
                    return self.answer(ApprovalDecision::AllowOnce)
                }
                KeyCode::Char('a' | 'A') if plain => {
                    return self.answer(ApprovalDecision::AllowForSession)
                }
                KeyCode::Char('n' | 'N') if plain => return self.answer(ApprovalDecision::Deny),
                KeyCode::Esc => return self.answer(ApprovalDecision::Deny),
                _ => {}
            }
            return Action::None;
        }
        if key.modifiers == KeyModifiers::CONTROL && matches!(key.code, KeyCode::Char('f' | 'F')) {
            if self.search.take().is_none() {
                self.leave_tools();
                self.theme_picker = None;
                self.search = Some(Search::new());
            }
            return Action::None;
        }
        if let Some(search) = &mut self.search {
            match key.code {
                KeyCode::Esc => self.search = None,
                KeyCode::PageUp => self.scroll_up(self.transcript_height),
                KeyCode::PageDown => self.scroll_down(self.transcript_height),
                _ => search.key(key),
            }
            return Action::None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('t' | 'T'))
        {
            self.toggle_thinking();
            return Action::None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('o' | 'O'))
        {
            self.toggle_tools_collapsed();
            return Action::None;
        }
        if key.code == KeyCode::F(3) {
            self.theme_picker = None;
            if self.focused_tool.is_some() {
                self.leave_tools();
            } else {
                self.focus_tool(false);
            }
            return Action::None;
        }
        if let Some(id) = self.focused_tool {
            match key.code {
                KeyCode::Esc => self.leave_tools(),
                KeyCode::Up => self.focus_tool(false),
                KeyCode::Down => self.focus_tool(true),
                KeyCode::Enter | KeyCode::Char(' ') => self.toggle_tool(id),
                KeyCode::PageUp => self.scroll_up(self.transcript_height),
                KeyCode::PageDown => self.scroll_down(self.transcript_height),
                KeyCode::End => self.follow(),
                _ => {}
            }
            return Action::None;
        }
        if let Some(index) = self.theme_picker {
            let count = ThemeName::ALL.len();
            let current = index.min(count - 1);
            match key.code {
                KeyCode::Esc => self.theme_picker = None,
                KeyCode::Up | KeyCode::BackTab => {
                    self.theme_picker = Some(if current == 0 { count - 1 } else { current - 1 });
                }
                KeyCode::Down | KeyCode::Tab => {
                    self.theme_picker = Some((current + 1) % count);
                }
                KeyCode::Home => self.theme_picker = Some(0),
                KeyCode::End => self.theme_picker = Some(count - 1),
                KeyCode::PageUp => self.scroll_up(self.transcript_height),
                KeyCode::PageDown => self.scroll_down(self.transcript_height),
                KeyCode::Enter | KeyCode::Char(' ') => {
                    self.theme_picker = None;
                    let chosen = ThemeName::ALL[current];
                    if chosen != self.theme {
                        return Action::SetTheme(chosen);
                    }
                    self.notify(format!("Theme unchanged ({})", self.theme.as_str()));
                }
                _ => {}
            }
            return Action::None;
        }
        let completion_count = if matches!(key.code, KeyCode::Up | KeyCode::Down | KeyCode::Esc) {
            self.completions().len()
        } else {
            0
        };
        match key.code {
            KeyCode::Esc if completion_count > 0 => {
                self.completions_dismissed = true;
                Action::None
            }
            KeyCode::Esc if !self.input.is_empty() => {
                self.clear_input();
                Action::None
            }
            KeyCode::Esc if self.active => Action::None,
            KeyCode::Esc => Action::Quit,
            KeyCode::PageUp => {
                self.scroll_up(self.transcript_height);
                Action::None
            }
            KeyCode::PageDown => {
                self.scroll_down(self.transcript_height);
                Action::None
            }
            KeyCode::End if self.scroll > 0 => {
                self.follow();
                Action::None
            }
            KeyCode::Tab if self.completions_dismissed => {
                self.reset_completions();
                Action::None
            }
            KeyCode::Tab => {
                self.apply_selected_completion();
                Action::None
            }
            KeyCode::Up if completion_count > 0 => {
                let current = self.completion_index.min(completion_count - 1);
                self.completion_index = if current == 0 {
                    completion_count - 1
                } else {
                    current - 1
                };
                Action::None
            }
            KeyCode::Down if completion_count > 0 => {
                let current = self.completion_index.min(completion_count - 1);
                self.completion_index = (current + 1) % completion_count;
                Action::None
            }
            KeyCode::Up => {
                if !self.input.move_up() {
                    self.history_prev();
                }
                Action::None
            }
            KeyCode::Down => {
                if !self.input.move_down() && self.history_cursor.is_some() {
                    self.history_next();
                }
                Action::None
            }
            KeyCode::Enter
                if key.modifiers.intersects(
                    KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL,
                ) =>
            {
                self.insert_newline();
                Action::None
            }
            KeyCode::Char('j' | 'J')
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                self.insert_newline();
                Action::None
            }
            KeyCode::Char('\n') => {
                self.insert_newline();
                Action::None
            }
            KeyCode::Enter => {
                if self.take_trailing_backslash_before_cursor() {
                    self.insert_newline();
                    Action::None
                } else if self.input_text().trim().is_empty() {
                    Action::None
                } else if self.active {
                    self.notify("Draft kept · Press Enter after this turn to send".into());
                    Action::None
                } else {
                    if !self.completions_dismissed {
                        let completions = self.completions();
                        if !completions.is_empty() {
                            let idx = self.completion_index.min(completions.len() - 1);
                            let insertion = &completions[idx].insertion;
                            if insertion.starts_with("/theme ") || insertion.starts_with("/resume ")
                            {
                                self.input.set_text(insertion);
                            }
                        }
                    }
                    self.completion_index = 0;
                    Action::Submit
                }
            }
            // Windows reports AltGr as Ctrl+Alt, and those keys type text.
            KeyCode::Char(character)
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.modifiers.contains(KeyModifiers::ALT) =>
            {
                if self.input_text().len() + character.len_utf8() <= MAX_INPUT_BYTES {
                    self.input.insert_char(character);
                    self.reset_completions();
                }
                Action::None
            }
            KeyCode::Char('u' | 'U') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.clear_input();
                Action::None
            }
            KeyCode::Char(character)
                if !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                if self.input_text().len() + character.len_utf8() <= MAX_INPUT_BYTES {
                    self.input.insert_char(character);
                    self.reset_completions();
                }
                Action::None
            }
            _ => {
                self.input.handle_key(key);
                self.reset_completions();
                Action::None
            }
        }
    }

    fn answer(&mut self, decision: ApprovalDecision) -> Action {
        self.approval = None;
        self.approval_view = ApprovalView::default();
        Action::Answer(decision)
    }

    fn insert_newline(&mut self) {
        if self.input_text().len() < MAX_INPUT_BYTES {
            self.input.insert_newline();
            self.reset_completions();
        }
    }

    fn take_trailing_backslash_before_cursor(&mut self) -> bool {
        let before = self.input.line_before_cursor();
        if before.ends_with('\\') && !before.ends_with("\\\\") {
            self.input.backspace();
            true
        } else {
            false
        }
    }

    fn apply_selected_completion(&mut self) {
        let items = self.completions();
        if items.is_empty() {
            return;
        }
        let idx = self.completion_index.min(items.len() - 1);
        let item = items[idx].clone();
        self.completion_index = 0;
        if item.replace_prefix.starts_with('/') {
            let suffix = if matches!(
                item.insertion.as_str(),
                "/mode"
                    | "/preset"
                    | "/system"
                    | "/attach"
                    | "/export"
                    | "/save"
                    | "/resume"
                    | "/model"
                    | "/sandbox"
                    | "/theme"
            ) {
                " "
            } else {
                ""
            };
            let keep_open = (item.insertion == "/resume" && !self.saved_sessions.is_empty())
                || item.insertion == "/theme";
            self.set_input_text(&format!("{}{suffix}", item.insertion));
            self.completions_dismissed = !keep_open;
            self.accepted_theme_preview = item
                .insertion
                .strip_prefix("/theme ")
                .and_then(|name| ThemeName::parse(name).ok());
            return;
        }
        // Replace the `@...` token immediately before the cursor.
        let before = self.input.line_before_cursor();
        if before.ends_with(&item.replace_prefix) {
            let replacement = format!("{} ", item.insertion);
            self.input
                .replace_before_cursor(item.replace_prefix.len(), &replacement);
            self.reset_completions();
        }
    }

    fn history_prev(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let next_idx = match self.history_cursor {
            None => {
                self.history_draft = self.input_text();
                self.input_history.len() - 1
            }
            Some(0) => 0,
            Some(idx) => idx - 1,
        };
        self.history_cursor = Some(next_idx);
        let value = self.input_history[next_idx].clone();
        self.set_input_text(&value);
        self.completions_dismissed = true;
    }

    fn history_next(&mut self) {
        let Some(idx) = self.history_cursor else {
            return;
        };
        if idx + 1 >= self.input_history.len() {
            self.history_cursor = None;
            let draft = std::mem::take(&mut self.history_draft);
            self.set_input_text(&draft);
            self.completions_dismissed = true;
        } else {
            let next_idx = idx + 1;
            self.history_cursor = Some(next_idx);
            let value = self.input_history[next_idx].clone();
            self.set_input_text(&value);
            self.completions_dismissed = true;
        }
    }

    pub fn take_input(&mut self) -> String {
        let text = self.input_text();
        if !text.trim().is_empty()
            && self.input_history.last().map(String::as_str) != Some(text.as_str())
        {
            self.input_history.push(text.clone());
            if self.input_history.len() > MAX_INPUT_HISTORY {
                self.input_history.remove(0);
            }
        }
        self.clear_input();
        text
    }

    fn clear_input(&mut self) {
        self.history_cursor = None;
        self.history_draft.clear();
        self.input.clear();
        self.reset_completions();
    }

    pub fn paste(&mut self, text: &str) {
        self.selection.cancel();
        if self.approval.is_some() || self.focused_tool.is_some() || self.theme_picker.is_some() {
            return;
        }
        if let Some(search) = &mut self.search {
            search.paste(text);
            return;
        }
        let current_len = self.input_text().len();
        let mut accepted = String::new();
        for character in text.replace("\r\n", "\n").chars() {
            let character = match character {
                '\r' | '\n' => '\n',
                other if other.is_control() => ' ',
                other => other,
            };
            if current_len + accepted.len() + character.len_utf8() > MAX_INPUT_BYTES {
                break;
            }
            accepted.push(character);
        }
        self.input.insert_str(&accepted);
        self.reset_completions();
    }

    pub fn clear(&mut self) {
        self.leave_tools();
        self.search = None;
        self.theme_picker = None;
        self.pending_attachments.clear();
        self.entries.clear();
        self.bytes = 0;
        self.follow();
        self.notify("Conversation cleared".into());
    }

    pub fn apply(&mut self, event: AgentEvent) {
        if matches!(
            event,
            AgentEvent::Error(_) | AgentEvent::Cancelled | AgentEvent::Completed
        ) {
            self.approval = None;
            self.approval_view = ApprovalView::default();
        }
        match event {
            AgentEvent::AssistantDelta(text) => {
                let text = display_text(text);
                self.note_stream_delta(&text);
                self.append(EntryKind::Assistant, &text);
            }
            AgentEvent::ReasoningDelta(text) => {
                let text = display_text(text);
                self.note_stream_delta(&text);
                self.append(EntryKind::Thinking, &text);
            }
            AgentEvent::ToolStarted(call) => {
                self.invalidate_last_height();
                self.turn_tools += 1;
                self.active_tool_started = Some(Instant::now());
                let summary = describe_call(&call);
                self.active_tool_label = Some(summary.clone());
                self.shell_active = call.function.name == self.shell;
                self.call_output = 0;
                self.tail = None;
                self.streamed = false;
                self.push_entry(Entry::tool(summary, ToolState::Running));
            }
            AgentEvent::ToolOutput { stream, chunk, .. } => {
                let kind = match stream {
                    OutputStream::Stdout => EntryKind::Stdout,
                    OutputStream::Stderr => EntryKind::Stderr,
                };
                self.streamed = true;
                self.tool_output(kind, &display_text(chunk));
            }
            AgentEvent::ToolFinished(result) => {
                self.shell_active = false;
                let elapsed_ms = self
                    .active_tool_started
                    .take()
                    .map(|started| started.elapsed().as_millis() as u64);
                self.active_tool_label = None;
                self.settle_running_tool(
                    if result.is_error {
                        ToolState::Failed
                    } else {
                        ToolState::Succeeded
                    },
                    elapsed_ms,
                );
                self.invalidate_last_height();
                // Streamed output is already shown; keep only the status line.
                let content = if std::mem::take(&mut self.streamed) {
                    result.content.lines().next().unwrap_or_default().to_owned()
                } else {
                    result.content
                };
                self.push(
                    if result.is_error {
                        EntryKind::Error
                    } else {
                        EntryKind::ToolResult
                    },
                    content,
                );
                if let Some(diff) = result.diff {
                    if !diff.is_empty() {
                        self.push(EntryKind::Diff, diff);
                    }
                }
            }
            AgentEvent::Status(text) => {
                self.push(EntryKind::Status, text);
            }
            AgentEvent::Warning(text) => {
                self.push(EntryKind::Warning, text);
            }
            AgentEvent::Error(error) => {
                self.finish_telemetry();
                self.active_tool_started = None;
                self.active_tool_label = None;
                self.background_label = None;
                self.settle_running_tool(ToolState::Failed, None);
                self.invalidate_last_height();
                self.active = false;
                self.push(EntryKind::Error, error.to_string());
            }
            AgentEvent::Cancelled => {
                self.finish_telemetry();
                self.active_tool_started = None;
                self.active_tool_label = None;
                self.background_label = None;
                self.settle_running_tool(ToolState::Failed, None);
                self.invalidate_last_height();
                self.active = false;
                let message = if self.shell_active {
                    "Turn cancelled; shell resetting to workspace root"
                } else {
                    "Turn cancelled"
                };
                self.shell_active = false;
                self.push(EntryKind::Status, message.to_owned());
            }
            AgentEvent::Completed => {
                let turn_elapsed = self.turn_started.map(|started| started.elapsed());
                let background = self.background_label.take().is_some();
                self.finish_telemetry();
                self.active_tool_started = None;
                self.active_tool_label = None;
                self.settle_running_tool(ToolState::Succeeded, None);
                self.invalidate_last_height();
                self.active = false;
                if background {
                    return;
                }
                let mut parts = vec!["Turn complete".to_owned()];
                if let Some(elapsed) = turn_elapsed.filter(|d| d.as_millis() >= 100) {
                    parts.push(format!("{:.1}s", elapsed.as_secs_f64()));
                }
                if self.turn_tools > 0 {
                    let noun = if self.turn_tools == 1 {
                        "tool"
                    } else {
                        "tools"
                    };
                    parts.push(format!("{} {noun}", self.turn_tools));
                }
                if let Some(tps) = self.last_tok_per_sec {
                    parts.push(format!("{tps:.1} tok/s"));
                }
                self.push(EntryKind::TurnFooter, parts.join(" · "));
            }
        }
    }

    fn note_stream_delta(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            let now = Instant::now();
            self.first_token_at = Some(now);
            if let Some(started) = self.turn_started {
                self.last_ttft_ms = Some(now.saturating_duration_since(started).as_millis() as u64);
            }
        }
        self.streamed_chars = self.streamed_chars.saturating_add(text.chars().count());
    }

    fn finish_telemetry(&mut self) {
        if let Some(first) = self.first_token_at.take() {
            let elapsed = first.elapsed().as_secs_f64();
            if elapsed > 0.05 && self.streamed_chars > 0 {
                self.last_tok_per_sec = Some((self.streamed_chars as f64 / 3.5) / elapsed);
            }
        }
        self.turn_started = None;
    }

    pub fn push(&mut self, kind: EntryKind, text: String) {
        let limit = entry_limit(kind);
        let text = display_text(text);
        let text = if text.len() > limit {
            format!("{} [clipped]", prefix(&text, limit - 10))
        } else {
            text
        };
        self.push_entry(Entry::new(kind, text));
    }

    fn push_entry(&mut self, mut entry: Entry) {
        if entry.kind == EntryKind::Tool {
            // Transcript indices shift during eviction and model call IDs can repeat across turns.
            entry.section = Some(ToolSection {
                id: self.next_tool_id,
                collapsed: self.tools_collapsed,
            });
            self.next_tool_id += 1;
        }
        entry.text = display_text(entry.text);
        self.bytes += entry.text.len();
        self.entries.push_back(entry);
        self.trim();
    }

    fn settle_running_tool(&mut self, state: ToolState, duration_ms: Option<u64>) {
        if let Some(entry) = self.entries.iter_mut().rev().find(|entry| {
            entry.kind == EntryKind::Tool && entry.tool_state == Some(ToolState::Running)
        }) {
            entry.tool_state = Some(state);
            if duration_ms.is_some() {
                entry.duration_ms = duration_ms;
            }
            entry.height = None;
        }
    }

    /// Adds text to the transcript, continuing the last entry when it has the same kind.
    fn append(&mut self, kind: EntryKind, mut text: &str) {
        let limit = entry_limit(kind);
        while !text.is_empty() {
            let room = match self.entries.back() {
                Some(last) if last.kind == kind => limit.saturating_sub(last.text.len()),
                _ => 0,
            };
            let continues = !prefix(text, room).is_empty();
            let part = prefix(text, if continues { room } else { limit });
            match self.entries.back_mut() {
                Some(last) if continues => last.text_mut().push_str(part),
                _ => self.entries.push_back(Entry::new(kind, part.to_owned())),
            }
            self.bytes += part.len();
            text = &text[part.len()..];
        }
        self.trim();
    }

    /// Shows a call's first MAX_CALL_OUTPUT_BYTES, then only its latest MAX_ENTRY_BYTES.
    fn tool_output(&mut self, kind: EntryKind, text: &str) {
        let mut rest = text;
        if self.tail.is_none() {
            let head = prefix(rest, MAX_CALL_OUTPUT_BYTES.saturating_sub(self.call_output));
            self.call_output += head.len();
            self.append(kind, head);
            rest = &rest[head.len()..];
            if rest.is_empty() {
                return;
            }
            self.push(EntryKind::Status, CLIPPED_OUTPUT.to_owned());
            self.tail = Some(0);
        }
        let mut count = self.tail.unwrap_or_default().min(self.entries.len());
        match self.entries.back_mut() {
            Some(last) if count > 0 && last.kind == kind => last.text_mut().push_str(rest),
            _ => {
                self.entries.push_back(Entry::new(kind, rest.to_owned()));
                count += 1;
            }
        }
        self.bytes += rest.len();
        let tail_bytes: usize = self
            .entries
            .iter()
            .rev()
            .take(count)
            .map(|entry| entry.text.len())
            .sum();
        let mut excess = tail_bytes.saturating_sub(MAX_ENTRY_BYTES);
        while excess > 0 && count > 0 {
            let index = self.entries.len() - count;
            let entry = &mut self.entries[index];
            if entry.text.len() <= excess {
                excess -= entry.text.len();
                self.bytes -= entry.text.len();
                self.entries.remove(index);
                self.removed_entry(index);
                count -= 1;
            } else {
                let mut cut = excess;
                while !entry.text.is_char_boundary(cut) {
                    cut += 1;
                }
                entry.text_mut().drain(..cut);
                self.bytes -= cut;
                excess = 0;
            }
        }
        self.tail = Some(count);
        self.trim();
    }

    fn trim(&mut self) {
        while self.entries.len() > MAX_ENTRIES || self.bytes > MAX_TRANSCRIPT_BYTES {
            if let Some(entry) = self.entries.pop_front() {
                if entry
                    .section
                    .is_some_and(|s| self.focused_tool == Some(s.id))
                {
                    self.leave_tools();
                }
                self.bytes -= entry.text.len();
                self.removed_entry(0);
            }
        }
    }
}

fn entry_limit(kind: EntryKind) -> usize {
    match kind {
        EntryKind::User | EntryKind::Assistant | EntryKind::Thinking => MAX_PROSE_ENTRY_BYTES,
        _ => MAX_ENTRY_BYTES,
    }
}

fn at_token_at_cursor(input: &Input) -> Option<String> {
    let before = input.line_before_cursor();
    let token_start = before
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
        .map_or(0, |(idx, ch)| idx + ch.len_utf8());
    let token = &before[token_start..];
    token.starts_with('@').then(|| token.to_owned())
}

pub(super) fn display_text(text: String) -> String {
    text.chars()
        .filter(|character| *character != '\r')
        .map(|character| {
            if character.is_control() && character != '\n' {
                ' '
            } else {
                character
            }
        })
        .collect()
}

pub(super) fn display_inline_text(text: &str) -> String {
    text.chars()
        .filter(|character| *character != '\r')
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect()
}

fn prefix(text: &str, limit: usize) -> &str {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::runtime::ApprovalKind;
    use crate::llm::ToolCall;
    use crate::tools::ToolResult;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn approval_prompt() -> ApprovalPrompt {
        ApprovalPrompt {
            call: ToolCall::new("id".into(), "bash".into(), "{}".into()),
            kind: ApprovalKind::PreCall,
            summary: "bash: ls".into(),
            detail: Some("ls".into()),
            session_pattern: "bash:ls".into(),
        }
    }

    #[test]
    fn displays_streamed_events_and_terminal_state() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("inspect".into());
        app.apply(AgentEvent::AssistantDelta("first ".into()));
        app.apply(AgentEvent::AssistantDelta("part".into()));
        assert_eq!(app.entries.back().unwrap().text, "first part");
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "id".into(),
            "pwsh".into(),
            "{}".into(),
        )));
        app.apply(AgentEvent::ToolOutput {
            call_id: "id".into(),
            stream: OutputStream::Stderr,
            chunk: "warning".into(),
        });
        app.apply(AgentEvent::ToolFinished(ToolResult {
            call_id: "id".into(),
            content: "exit code: 0".into(),
            is_error: false,
            diff: None,
        }));
        app.apply(AgentEvent::Completed);
        assert!(!app.active);
        assert_eq!(app.entries[3].kind, EntryKind::Stderr);
        assert!(app.entries.back().unwrap().text.contains("complete"));
    }

    #[test]
    fn caps_transcript_without_cutting_utf8() {
        let mut app = App::new("local".into(), "bash".into());
        for _ in 0..600 {
            app.push(EntryKind::Stdout, "é".repeat(3000));
        }
        assert!(app.entries.len() <= MAX_ENTRIES);
        assert!(app.bytes <= MAX_TRANSCRIPT_BYTES);
        assert!(app
            .entries
            .iter()
            .all(|entry| entry.text.len() <= MAX_ENTRY_BYTES));
        assert!(app.entries.back().unwrap().text.ends_with("[clipped]"));
    }

    #[test]
    fn altgr_characters_are_typed_and_pastes_keep_newlines() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.key(KeyEvent::new(
            KeyCode::Char('@'),
            KeyModifiers::CONTROL | KeyModifiers::ALT,
        ));
        app.paste("one\r\ntwo\tthree");
        assert_eq!(app.input_text(), "@one\ntwo three");
        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert!(app.input_text().is_empty());
    }

    #[test]
    fn shift_or_alt_enter_inserts_newline_while_enter_submits() {
        let mut app = App::new("local".into(), "bash".into());
        app.key(key(KeyCode::Char('a')));
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT)),
            Action::None
        );
        app.key(key(KeyCode::Char('b')));
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT)),
            Action::None
        );
        app.key(key(KeyCode::Char('c')));
        assert_eq!(app.input_text(), "a\nb\nc");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.take_input(), "a\nb\nc");
    }

    #[test]
    fn shows_commands_merges_output_and_clips_long_calls() {
        let output = |chunk: String| AgentEvent::ToolOutput {
            call_id: "id".into(),
            stream: OutputStream::Stdout,
            chunk,
        };
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("run".into());
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "id".into(),
            "pwsh".into(),
            r#"{"command":"cargo test"}"#.into(),
        )));
        assert_eq!(app.entries.back().unwrap().text, "pwsh: cargo test");
        for _ in 0..3 {
            app.apply(output("line\n".into()));
        }
        assert_eq!(app.entries.back().unwrap().text, "line\nline\nline\n");
        for index in 0..200 {
            app.apply(output(format!("{index:0>200}\n")));
        }
        let marker = app
            .entries
            .iter()
            .position(|entry| entry.text == CLIPPED_OUTPUT)
            .expect("clipped marker");
        let head: usize = app
            .entries
            .iter()
            .take(marker)
            .skip(2)
            .map(|entry| entry.text.len())
            .sum();
        let tail: usize = app
            .entries
            .iter()
            .skip(marker + 1)
            .map(|entry| entry.text.len())
            .sum();
        assert!(
            head <= MAX_CALL_OUTPUT_BYTES && tail <= MAX_ENTRY_BYTES,
            "{head} {tail}"
        );
        assert!(app.entries.back().unwrap().text.ends_with("199\n"));

        app.apply(AgentEvent::ToolFinished(ToolResult {
            call_id: "id".into(),
            content: "exit code: 0\nstdout:\nline\n".into(),
            is_error: false,
            diff: None,
        }));
        assert_eq!(app.entries.back().unwrap().text, "exit code: 0");
    }

    #[test]
    fn reasoning_is_shown_as_a_separate_thinking_entry() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("plan".into());
        app.apply(AgentEvent::ReasoningDelta("step one, ".into()));
        app.apply(AgentEvent::ReasoningDelta("step two".into()));
        app.apply(AgentEvent::AssistantDelta("answer".into()));
        let entries: Vec<_> = app
            .entries
            .iter()
            .map(|entry| (entry.kind, entry.text.as_str()))
            .collect();
        assert_eq!(
            entries,
            [
                (EntryKind::User, "plan"),
                (EntryKind::Thinking, "step one, step two"),
                (EntryKind::Assistant, "answer"),
            ]
        );
    }

    #[test]
    fn keeps_the_remainder_of_a_split_assistant_delta() {
        let mut app = App::new("local".into(), "bash".into());
        app.apply(AgentEvent::AssistantDelta(
            "a".repeat(MAX_PROSE_ENTRY_BYTES - 2),
        ));
        app.apply(AgentEvent::AssistantDelta("é next".into()));
        assert_eq!(app.entries.len(), 2);
        let joined = app
            .entries
            .iter()
            .map(|entry| entry.text.as_str())
            .collect::<String>();
        assert!(joined.ends_with("é next"));

        // Normal >4 KiB responses remain a single intact entry for Markdown rendering.
        let mut prose = App::new("local".into(), "bash".into());
        prose.apply(AgentEvent::AssistantDelta(
            "x".repeat(MAX_ENTRY_BYTES + 500),
        ));
        assert_eq!(prose.entries.len(), 1);
    }

    #[test]
    fn supports_input_history_completions_and_toggles() {
        let mut app = App::new("local".into(), "bash".into());
        app.workspace_files = vec!["src/main.rs".into(), "src/tui/ui.rs".into()];

        app.paste("first prompt");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.take_input(), "first prompt");

        app.paste("second prompt");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.take_input(), "second prompt");

        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "second prompt");
        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "first prompt");
        app.key(key(KeyCode::Down));
        assert_eq!(app.input_text(), "second prompt");
        app.key(key(KeyCode::Down));
        assert!(app.input_text().is_empty());

        app.paste("/mo");
        assert!(app
            .completions()
            .iter()
            .any(|item| item.insertion == "/mode"));
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/mode ");

        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.paste("check @ui");
        assert_eq!(app.completions()[0].insertion, "@src/tui/ui.rs");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "check @src/tui/ui.rs ");

        assert!(app.thinking_collapsed);
        app.key(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::CONTROL));
        assert!(!app.thinking_collapsed);
        assert!(app.tools_collapsed);
        app.key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL));
        assert!(!app.tools_collapsed);

        // Down selects the second completion item and Tab inserts it.
        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.paste("open @");
        let list = app.completions();
        assert!(list.len() >= 2);
        app.key(key(KeyCode::Down));
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), format!("open {} ", list[1].insertion));
    }

    #[test]
    fn tracks_tool_state_results_and_turn_footer() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("check files".into());
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "t1".into(),
            "str_replace_editor".into(),
            r#"{"command":"view","path":"src/lib.rs"}"#.into(),
        )));
        assert_eq!(
            app.entries.back().unwrap().tool_state,
            Some(ToolState::Running)
        );

        app.apply(AgentEvent::ToolFinished(ToolResult {
            call_id: "t1".into(),
            content: "1: fn main() {}\n2: // ok\n".into(),
            is_error: false,
            diff: None,
        }));
        let tool_entry = app
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Tool)
            .unwrap();
        assert_eq!(tool_entry.tool_state, Some(ToolState::Succeeded));
        assert_eq!(app.entries.back().unwrap().kind, EntryKind::ToolResult);

        app.apply(AgentEvent::Completed);
        let footer = app.entries.back().unwrap();
        assert_eq!(footer.kind, EntryKind::TurnFooter);
        assert!(footer.text.contains("Turn complete"));
        assert!(footer.text.contains("1 tool"));
    }

    #[test]
    fn edits_utf8_input_and_keeps_drafts_until_submitted_while_idle() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.key(key(KeyCode::Char('a')));
        app.key(key(KeyCode::Char('é')));
        app.key(key(KeyCode::Left));
        app.key(key(KeyCode::Char('b')));
        assert_eq!(app.input_text(), "abé");
        app.key(key(KeyCode::Delete));
        assert_eq!(app.input_text(), "ab");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.take_input(), "ab");
        app.begin_turn("ab".into());
        assert_eq!(app.key(key(KeyCode::Char('x'))), Action::None);
        app.paste("y\nz");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input_text(), "xy\nz");
        app.request_approval(approval_prompt());
        app.paste("ignored");
        assert_eq!(
            app.key(key(KeyCode::Esc)),
            Action::Answer(ApprovalDecision::Deny)
        );
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Action::Cancel
        );
        app.apply(AgentEvent::Cancelled);
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.take_input(), "xy\nz");
        app.begin_turn("xy\nz".into());
        app.paste("/mo");
        app.key(key(KeyCode::Tab));
        app.apply(AgentEvent::Completed);
        assert_eq!(app.input_text(), "/mode ");
    }

    #[test]
    fn escape_dismisses_then_clears_and_idle_ctrl_c_clears_before_quitting() {
        let mut app = App::new("local".into(), "bash".into());
        app.paste("/m");
        assert_eq!(app.key(key(KeyCode::Esc)), Action::None);
        assert!(app.completions().is_empty());
        assert_eq!(app.input_text(), "/m");
        app.key(key(KeyCode::Char('o')));
        assert!(!app.completions().is_empty());
        app.key(key(KeyCode::Esc));
        assert_eq!(app.key(key(KeyCode::Esc)), Action::None);
        assert!(app.input_text().is_empty());
        assert_eq!(app.key(key(KeyCode::Esc)), Action::Quit);
        let ctrl_c = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        app.paste("unfinished");
        assert_eq!(app.key(ctrl_c), Action::None);
        assert!(app.input_text().is_empty());
        assert_eq!(app.key(ctrl_c), Action::Quit);
    }

    #[test]
    fn approval_keys_answer_only_while_a_request_is_pending() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("run".into());
        assert_eq!(app.key(key(KeyCode::Char('y'))), Action::None);
        app.request_approval(approval_prompt());
        for modifier in [KeyModifiers::CONTROL, KeyModifiers::ALT] {
            for ch in ['y', 'Y', 'a', 'A', 'n', 'N'] {
                assert_eq!(
                    app.key(KeyEvent::new(KeyCode::Char(ch), modifier)),
                    Action::None,
                    "expected {modifier:?}+{ch} to be ignored in approval modal"
                );
                assert!(app.approval.is_some());
            }
        }
        assert_eq!(app.key(key(KeyCode::Char('x'))), Action::None);
        assert_eq!(
            app.key(key(KeyCode::Char('y'))),
            Action::Answer(ApprovalDecision::AllowOnce)
        );
        assert!(app.approval.is_none());
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('Y'))),
            Action::Answer(ApprovalDecision::AllowOnce)
        );
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('a'))),
            Action::Answer(ApprovalDecision::AllowForSession)
        );
        assert!(app.approval.is_none());
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('A'))),
            Action::Answer(ApprovalDecision::AllowForSession)
        );
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('n'))),
            Action::Answer(ApprovalDecision::Deny)
        );
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('N'))),
            Action::Answer(ApprovalDecision::Deny)
        );
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Esc)),
            Action::Answer(ApprovalDecision::Deny)
        );
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Action::Cancel
        );
        app.apply(AgentEvent::Cancelled);
        assert!(app.approval.is_none());
        assert_eq!(app.input_text(), "y");
    }

    #[test]
    fn scrolls_independently_of_input_and_respects_empty_prompt() {
        let mut app = App::new("local".into(), "bash".into());
        app.transcript_height = 17;
        app.key(key(KeyCode::Char(' ')));
        assert_eq!(app.key(key(KeyCode::Enter)), Action::None);
        app.key(key(KeyCode::PageUp));
        assert_eq!(app.scroll, 17);
        app.key(key(KeyCode::PageDown));
        assert_eq!(app.scroll, 0);
    }

    #[test]
    fn indicates_shell_reset_only_when_a_shell_call_was_active() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("run".into());
        app.apply(AgentEvent::ToolStarted(ToolCall::new(
            "id".into(),
            "pwsh".into(),
            "{}".into(),
        )));
        app.apply(AgentEvent::Cancelled);
        assert!(app.entries.back().unwrap().text.contains("shell resetting"));

        app.begin_turn("another".into());
        app.apply(AgentEvent::Cancelled);
        assert_eq!(app.entries.back().unwrap().text, "Turn cancelled");
    }

    #[test]
    fn preserves_two_turns_and_filters_terminal_control_chars() {
        let mut app = App::new("local".into(), "bash".into());
        app.begin_turn("first".into());
        app.apply(AgentEvent::AssistantDelta("reply\x1b[31m\r\n".into()));
        app.apply(AgentEvent::Completed);
        app.begin_turn("second".into());
        app.apply(AgentEvent::AssistantDelta("another reply".into()));
        app.apply(AgentEvent::Completed);
        assert_eq!(
            app.entries
                .iter()
                .filter(|entry| entry.kind == EntryKind::User)
                .count(),
            2
        );
        assert_eq!(
            app.entries
                .iter()
                .filter(|entry| entry.kind == EntryKind::Assistant)
                .count(),
            2
        );
        assert!(app
            .entries
            .iter()
            .all(|entry| !entry.text.contains('\x1b') && !entry.text.contains('\r')));
        assert!(!app.active);
    }

    #[test]
    fn supports_shift_alt_ctrl_enter_ctrl_j_and_backslash_newlines() {
        let mut app = App::new("local".into(), "bash".into());

        // Shift+Enter, Alt+Enter, Ctrl+Enter, Ctrl+J, and literal '\n' insert newlines even from empty.
        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT));
        assert_eq!(app.input_text(), "\n");

        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::ALT));
        assert_eq!(app.input_text(), "\n\n");

        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL));
        assert_eq!(app.input_text(), "\n\n\n");

        app.key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::CONTROL));
        assert_eq!(app.input_text(), "\n\n\n\n");

        app.key(KeyEvent::new(KeyCode::Char('\n'), KeyModifiers::NONE));
        assert_eq!(app.input_text(), "\n\n\n\n\n");

        // Typing `hello\` + plain Enter strips the single backslash and inserts a newline.
        app.set_input_text("hello\\");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::None);
        assert_eq!(app.input_text(), "hello\n");

        // Double backslash `hello\\` + plain Enter submits normally.
        app.set_input_text("hello\\\\");
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
    }

    #[test]
    fn completions_handle_multibyte_unicode_whitespace_without_panicking() {
        let mut app = App::new("local".into(), "bash".into());
        app.workspace_files = vec!["src/lib.rs".into(), "Cargo.toml".into()];

        app.set_input_text("hello\u{00A0}");
        assert!(app.completions().is_empty());

        app.set_input_text("hello\u{00A0}@src");
        let items = app.completions();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].insertion, "@src/lib.rs");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "hello\u{00A0}@src/lib.rs ");

        app.set_input_text("检查\u{3000}@Cargo");
        let items = app.completions();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].insertion, "@Cargo.toml");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "检查\u{3000}@Cargo.toml ");
    }

    #[test]
    fn completes_save_and_resume_session_names() {
        use std::path::PathBuf;

        use crate::agent::session::SessionSummary;

        let mut app = App::new("local".into(), "bash".into());
        app.saved_sessions = vec![
            SessionSummary {
                id: "latest".into(),
                path: PathBuf::from("/tmp/latest.jsonl"),
                created_at: 2,
                workspace: None,
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 2,
                preview: "In progress".into(),
                is_latest: true,
            },
            SessionSummary {
                id: "auth-refactor".into(),
                path: PathBuf::from("/tmp/auth-refactor.jsonl"),
                created_at: 1,
                workspace: None,
                model: Some("local".into()),
                mode: Some(AgentMode::Agent),
                message_count: 4,
                preview: "Fix auth middleware".into(),
                is_latest: false,
            },
        ];

        app.paste("/sa");
        assert!(app
            .completions()
            .iter()
            .any(|item| item.insertion == "/save"));
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/save ");

        app.key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL));
        app.paste("/res");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/resume ");
        let items = app.completions();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].insertion, "/resume latest");
        assert!(
            items[0].description.starts_with("(unsaved) "),
            "{:?}",
            items[0]
        );
        assert_eq!(items[1].insertion, "/resume auth-refactor");

        app.paste("AUTH");
        let filtered = app.completions();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].insertion, "/resume auth-refactor");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/resume auth-refactor");
        assert!(app.completions().is_empty());
    }

    #[test]
    fn resume_completions_submit_highlighted_preserve_exact_and_respect_esc() {
        use std::path::PathBuf;

        use crate::agent::session::SessionSummary;

        let make_summary = |id: &str, created_at: u64, is_latest: bool| SessionSummary {
            id: id.into(),
            path: PathBuf::from(format!("/tmp/{id}.jsonl")),
            created_at,
            workspace: None,
            model: Some("local".into()),
            mode: Some(AgentMode::Agent),
            message_count: 2,
            preview: format!("preview {id}"),
            is_latest,
        };

        let mut app = App::new("local".into(), "bash".into());
        app.saved_sessions = vec![
            make_summary("latest", 2, true),
            make_summary("auth-refactor", 1, false),
        ];

        // Typing "/resume ", pressing Down, then Enter submits the highlighted session.
        app.paste("/resume ");
        app.key(key(KeyCode::Down));
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume auth-refactor");

        // Completing "/res" with Tab leaves completions open; Down + Enter submits selected.
        app.clear_input();
        app.paste("/res");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/resume ");
        app.key(key(KeyCode::Down));
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume auth-refactor");

        // Dismissing with Esc prevents Enter from applying the previously highlighted session.
        app.clear_input();
        app.paste("/resume ");
        app.key(key(KeyCode::Down));
        assert_eq!(app.key(key(KeyCode::Esc)), Action::None);
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume ");

        // Exact typed name stays selected even when a newer session contains it as a substring.
        app.saved_sessions = vec![
            make_summary("auth-refactor", 3, false),
            make_summary("auth", 2, false),
        ];
        app.clear_input();
        app.paste("/resume auth");
        assert_eq!(app.completion_index, 1);
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume auth");

        // Pressing Up from exact match selects the sibling session and submits it.
        app.clear_input();
        app.paste("/resume auth");
        app.key(key(KeyCode::Up));
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume auth-refactor");

        // Case-insensitive exact match works for reserved "latest".
        app.saved_sessions = vec![
            make_summary("latest-backup", 3, false),
            make_summary("latest", 2, true),
        ];
        app.clear_input();
        app.paste("/resume LATEST");
        assert_eq!(app.completion_index, 1);
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/resume latest");
    }

    #[test]
    fn completes_theme_names() {
        let mut app = App::new("local".into(), "bash".into());
        app.paste("/the");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/theme ");
        let items = app.completions();
        assert_eq!(items.len(), ThemeName::ALL.len());
        assert_eq!(items[0].insertion, "/theme default");

        app.paste("HI");
        let filtered = app.completions();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].insertion, "/theme high-contrast");
        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/theme high-contrast");
        assert!(app.completions().is_empty());
    }

    #[test]
    fn theme_picker_previews_live_applies_on_enter_and_reverts_on_escape() {
        let mut app = App::new("local".into(), "bash".into()).with_theme(ThemeName::Default);
        app.open_theme_picker();
        assert_eq!(app.effective_theme(), ThemeName::Default);
        assert!(app.completions().is_empty());

        app.key(key(KeyCode::Down));
        assert_eq!(app.effective_theme(), ThemeName::Dark);
        assert_eq!(app.theme, ThemeName::Default);

        assert_eq!(app.key(key(KeyCode::Esc)), Action::None);
        assert!(app.theme_picker.is_none());
        assert_eq!(app.effective_theme(), ThemeName::Default);

        app.open_theme_picker();
        app.key(key(KeyCode::Down));
        assert_eq!(
            app.key(key(KeyCode::Enter)),
            Action::SetTheme(ThemeName::Dark)
        );
        assert!(app.theme_picker.is_none());
    }

    #[test]
    fn theme_completions_preview_live_and_enter_applies_highlighted_theme() {
        let mut app = App::new("local".into(), "bash".into()).with_theme(ThemeName::Dark);
        app.paste("/theme ");
        assert_eq!(app.effective_theme(), ThemeName::Dark);

        app.key(key(KeyCode::Down));
        assert_eq!(app.effective_theme(), ThemeName::Light);

        app.key(key(KeyCode::Tab));
        assert_eq!(app.input_text(), "/theme light");
        assert!(app.completions().is_empty());
        assert_eq!(app.effective_theme(), ThemeName::Light);

        app.key(key(KeyCode::Esc));
        assert_eq!(app.input_text(), "");
        assert_eq!(app.effective_theme(), ThemeName::Dark);

        app.paste("/theme ");
        assert_eq!(app.effective_theme(), ThemeName::Dark);
        app.key(key(KeyCode::Down));
        assert_eq!(app.effective_theme(), ThemeName::Light);
        assert_eq!(app.key(key(KeyCode::Enter)), Action::Submit);
        assert_eq!(app.input_text(), "/theme light");
    }

    #[test]
    fn input_history_traverses_slash_commands_and_file_mentions_without_getting_trapped() {
        let mut app = App::new("local".into(), "bash".into());
        app.workspace_files = vec!["Cargo.toml".into()];
        for entry in ["first", "/help", "check @Cargo.toml"] {
            app.set_input_text(entry);
            app.take_input();
        }

        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "check @Cargo.toml");
        assert!(app.completions().is_empty());

        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "/help");
        assert!(app.completions().is_empty());

        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "first");

        app.key(key(KeyCode::Down));
        assert_eq!(app.input_text(), "/help");
        assert!(app.completions().is_empty());

        app.key(key(KeyCode::Down));
        assert_eq!(app.input_text(), "check @Cargo.toml");

        app.key(key(KeyCode::Down));
        assert_eq!(app.input_text(), "");

        // Tab re-opens completions on a recalled slash command.
        app.key(key(KeyCode::Up));
        app.key(key(KeyCode::Up));
        assert_eq!(app.input_text(), "/help");
        assert!(app.completions().is_empty());
        app.key(key(KeyCode::Tab));
        assert!(!app.completions().is_empty());
    }

    #[test]
    fn paste_cancels_active_transcript_mouse_drag() {
        use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
        use ratatui::backend::TestBackend;
        use ratatui::layout::Rect;
        use ratatui::Terminal;

        let mut app = App::new("local".into(), "bash".into());
        let area = Rect::new(0, 0, 20, 4);
        let mut terminal = Terminal::new(TestBackend::new(20, 4)).unwrap();
        terminal
            .draw(|frame| {
                app.selection.render(
                    frame,
                    area,
                    vec![ratatui::text::Line::raw("first")],
                    0,
                    vec![],
                    vec![crate::tui::selection::CopyRow::Plain],
                );
            })
            .unwrap();
        app.selection.mouse(MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        });
        app.paste("/h");
        // If drag had remained active, Selection::render would keep the frozen "first" frame.
        terminal
            .draw(|frame| {
                app.selection.render(
                    frame,
                    area,
                    vec![ratatui::text::Line::raw("updated")],
                    0,
                    vec![],
                    vec![crate::tui::selection::CopyRow::Plain],
                );
            })
            .unwrap();
        let row: String = (0..7)
            .map(|x| terminal.backend().buffer()[(x, 0)].symbol())
            .collect();
        assert_eq!(row, "updated");
    }
}
