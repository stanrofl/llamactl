use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use tui_textarea::TextArea;

use crate::agent::events::{describe_call, AgentEvent};
use crate::agent::runtime::{ApprovalDecision, ApprovalPrompt};
use crate::config::SandboxMode;
use crate::llm::Message;
use crate::tools::OutputStream;

const MAX_ENTRIES: usize = 512;
const MAX_TRANSCRIPT_BYTES: usize = 128 * 1024;
const MAX_ENTRY_BYTES: usize = 4096;
const MAX_INPUT_BYTES: usize = 16 * 1024;
const MAX_CALL_OUTPUT_BYTES: usize = 16 * 1024;
const CLIPPED_OUTPUT: &str = "[... output clipped; latest output below ...]";

#[derive(Debug, PartialEq, Eq)]
pub enum Action {
    None,
    /// The input is ready to send; the caller takes it with `take_input`.
    Submit,
    /// Answers the pending approval request.
    Answer(ApprovalDecision),
    Cancel,
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryKind {
    User,
    Assistant,
    Thinking,
    Tool,
    Diff,
    Stdout,
    Stderr,
    Status,
    Error,
}

pub struct Entry {
    pub kind: EntryKind,
    pub text: String,
    /// Wrapped line count at a width, kept by the renderer and cleared when `text` changes.
    pub(super) height: Option<(u16, usize)>,
}

impl Entry {
    fn new(kind: EntryKind, text: String) -> Self {
        Self {
            kind,
            text,
            height: None,
        }
    }

    fn text_mut(&mut self) -> &mut String {
        self.height = None;
        &mut self.text
    }
}

fn new_textarea() -> TextArea<'static> {
    let mut textarea = TextArea::default();
    textarea.set_cursor_line_style(ratatui::style::Style::default());
    textarea
}

pub struct App {
    pub model: String,
    pub shell: String,
    pub sandbox_mode: SandboxMode,
    pub entries: VecDeque<Entry>,
    pub textarea: TextArea<'static>,
    pub active: bool,
    pub approval: Option<ApprovalPrompt>,
    pub scroll: usize,
    shell_active: bool,
    bytes: usize,
    call_output: usize,
    tail: Option<usize>,
    streamed: bool,
}

impl App {
    pub fn new(model: String, shell: String) -> Self {
        Self {
            model,
            shell,
            sandbox_mode: SandboxMode::WorkspaceWrite,
            entries: VecDeque::new(),
            textarea: new_textarea(),
            active: false,
            approval: None,
            scroll: 0,
            shell_active: false,
            bytes: 0,
            call_output: 0,
            tail: None,
            streamed: false,
        }
    }

    pub fn with_sandbox_mode(mut self, mode: SandboxMode) -> Self {
        self.sandbox_mode = mode;
        self
    }

    pub fn load_history(&mut self, history: &[Message]) {
        for message in history {
            match message {
                Message::System { .. } => {}
                Message::User { content } => self.push(EntryKind::User, content.clone()),
                Message::Assistant {
                    content,
                    tool_calls,
                    ..
                } => {
                    if let Some(text) = content.as_deref().filter(|s| !s.is_empty()) {
                        self.push(EntryKind::Assistant, text.to_owned());
                    }
                    for call in tool_calls {
                        self.push(EntryKind::Tool, describe_call(call));
                    }
                }
                Message::Tool { content, .. } => {
                    let line = content.lines().next().unwrap_or_default().to_owned();
                    let kind = if content.starts_with("Error:") {
                        EntryKind::Error
                    } else {
                        EntryKind::Status
                    };
                    self.push(kind, line);
                }
            }
        }
    }

    pub fn input_text(&self) -> String {
        self.textarea.lines().join("\n")
    }

    pub fn scroll_up(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_add(lines);
    }

    pub fn scroll_down(&mut self, lines: usize) {
        self.scroll = self.scroll.saturating_sub(lines);
    }

    pub fn begin_turn(&mut self, prompt: String) {
        self.active = true;
        self.scroll = 0;
        self.push(EntryKind::User, prompt);
    }

    /// Shows the approval modal for `prompt`.
    pub fn request_approval(&mut self, prompt: ApprovalPrompt) {
        self.approval = Some(prompt);
        self.scroll = 0;
    }

    pub fn key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::None;
        }
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C'))
        {
            return if self.active {
                Action::Cancel
            } else {
                Action::Quit
            };
        }
        if self.approval.is_some() {
            return match key.code {
                KeyCode::Char('y' | 'Y') => {
                    self.approval = None;
                    Action::Answer(ApprovalDecision::AllowOnce)
                }
                KeyCode::Char('a' | 'A') => {
                    self.approval = None;
                    Action::Answer(ApprovalDecision::AllowForSession)
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.approval = None;
                    Action::Answer(ApprovalDecision::Deny)
                }
                _ => Action::None,
            };
        }
        match key.code {
            KeyCode::Esc if !self.active => Action::Quit,
            KeyCode::PageUp => {
                self.scroll_up(10);
                Action::None
            }
            KeyCode::PageDown => {
                self.scroll_down(10);
                Action::None
            }
            KeyCode::End if self.active || (self.scroll > 0 && self.input_text().is_empty()) => {
                self.scroll = 0;
                Action::None
            }
            _ if self.active => Action::None,
            KeyCode::Enter
                if key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                if self.input_text().len() < MAX_INPUT_BYTES {
                    self.textarea.insert_newline();
                }
                Action::None
            }
            KeyCode::Enter => {
                if self.input_text().trim().is_empty() {
                    Action::None
                } else {
                    Action::Submit
                }
            }
            // Windows reports AltGr as Ctrl+Alt, and those keys type text.
            KeyCode::Char(character)
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && key.modifiers.contains(KeyModifiers::ALT) =>
            {
                if self.input_text().len() + character.len_utf8() <= MAX_INPUT_BYTES {
                    self.textarea.insert_char(character);
                }
                Action::None
            }
            KeyCode::Char('u' | 'U') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.textarea = new_textarea();
                Action::None
            }
            KeyCode::Char(character)
                if !key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                if self.input_text().len() + character.len_utf8() <= MAX_INPUT_BYTES {
                    self.textarea.insert_char(character);
                }
                Action::None
            }
            _ => {
                self.textarea.input(key);
                Action::None
            }
        }
    }

    pub fn take_input(&mut self) -> String {
        let text = self.input_text();
        self.textarea = new_textarea();
        text
    }

    pub fn paste(&mut self, text: &str) {
        if self.active {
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
        self.textarea.insert_str(&accepted);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
        self.scroll = 0;
        self.push(EntryKind::Status, "Conversation cleared".to_owned());
    }

    pub fn apply(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::AssistantDelta(text) => {
                self.append(EntryKind::Assistant, &display_text(text));
            }
            AgentEvent::ReasoningDelta(text) => {
                self.append(EntryKind::Thinking, &display_text(text));
            }
            AgentEvent::ToolStarted(call) => {
                self.shell_active = call.function.name == self.shell;
                self.call_output = 0;
                self.tail = None;
                self.streamed = false;
                self.push(EntryKind::Tool, describe_call(&call));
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
                        EntryKind::Status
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
            AgentEvent::Error(error) => {
                self.active = false;
                self.approval = None;
                self.push(EntryKind::Error, error.to_string());
            }
            AgentEvent::Cancelled => {
                self.active = false;
                self.approval = None;
                let message = if self.shell_active {
                    "Turn cancelled; shell resetting to workspace root"
                } else {
                    "Turn cancelled"
                };
                self.shell_active = false;
                self.push(EntryKind::Status, message.to_owned());
            }
            AgentEvent::Completed => {
                self.active = false;
                self.approval = None;
                self.push(EntryKind::Status, "Turn complete".to_owned());
            }
        }
    }

    pub fn push(&mut self, kind: EntryKind, text: String) {
        let text = display_text(text);
        let text = if text.len() > MAX_ENTRY_BYTES {
            format!("{} [clipped]", prefix(&text, MAX_ENTRY_BYTES - 10))
        } else {
            text
        };
        self.bytes += text.len();
        self.entries.push_back(Entry::new(kind, text));
        self.trim();
    }

    /// Adds text to the transcript, continuing the last entry when it has the same kind.
    fn append(&mut self, kind: EntryKind, mut text: &str) {
        while !text.is_empty() {
            let room = match self.entries.back() {
                Some(last) if last.kind == kind => MAX_ENTRY_BYTES.saturating_sub(last.text.len()),
                _ => 0,
            };
            let continues = !prefix(text, room).is_empty();
            let part = prefix(text, if continues { room } else { MAX_ENTRY_BYTES });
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
                self.bytes -= entry.text.len();
            }
        }
    }
}

fn display_text(text: String) -> String {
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
        app.apply(AgentEvent::AssistantDelta("a".repeat(MAX_ENTRY_BYTES - 2)));
        app.apply(AgentEvent::AssistantDelta("é next".into()));
        assert_eq!(app.entries.len(), 2);
        let joined = app
            .entries
            .iter()
            .map(|entry| entry.text.as_str())
            .collect::<String>();
        assert!(joined.ends_with("é next"));
    }

    #[test]
    fn edits_utf8_input_and_submits_only_when_idle() {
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
        assert!(app.input_text().is_empty());
        assert_eq!(
            app.key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Action::Cancel
        );
        app.apply(AgentEvent::Cancelled);
        assert_eq!(app.key(key(KeyCode::Esc)), Action::Quit);
    }

    #[test]
    fn approval_keys_answer_only_while_a_request_is_pending() {
        let mut app = App::new("local".into(), "pwsh".into());
        app.begin_turn("run".into());
        assert_eq!(app.key(key(KeyCode::Char('y'))), Action::None);
        app.request_approval(approval_prompt());
        assert_eq!(app.key(key(KeyCode::Char('x'))), Action::None);
        assert_eq!(
            app.key(key(KeyCode::Char('y'))),
            Action::Answer(ApprovalDecision::AllowOnce)
        );
        assert!(app.approval.is_none());
        app.request_approval(approval_prompt());
        assert_eq!(
            app.key(key(KeyCode::Char('a'))),
            Action::Answer(ApprovalDecision::AllowForSession)
        );
        assert!(app.approval.is_none());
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
        assert!(app.input_text().is_empty());
    }

    #[test]
    fn scrolls_independently_of_input_and_respects_empty_prompt() {
        let mut app = App::new("local".into(), "bash".into());
        app.key(key(KeyCode::Char(' ')));
        assert_eq!(app.key(key(KeyCode::Enter)), Action::None);
        app.key(key(KeyCode::PageUp));
        assert_eq!(app.scroll, 10);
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
}
