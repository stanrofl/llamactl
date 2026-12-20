use std::borrow::Cow;
use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::{
    builtin_presets, AgentMode, DEFAULT_AGENT_SYSTEM_PROMPT, DEFAULT_CHAT_SYSTEM_PROMPT,
};
use crate::llm::{Message, PromptContext, UserPrompt};
use crate::tools::ToolRegistry;

const ELIDED: &str = "[output elided to fit the history budget]";
/// Approximate JSON framing added per message and per tool call.
const FRAMING_BYTES: usize = 32;
const CHARS_PER_TOKEN: f64 = 3.5;

static NEXT_SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum LogRecord {
    Meta {
        id: String,
        created_at: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workspace: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<AgentMode>,
    },
    Message {
        message: Message,
    },
    Mode {
        mode: AgentMode,
    },
    SystemPrompt {
        content: String,
    },
    Rewind {
        keep: usize,
    },
}

fn parse_log_record(line: &str) -> serde_json::Result<LogRecord> {
    let mut record = serde_json::from_str(line)
        .or_else(|_| serde_json::from_str(line).map(|message| LogRecord::Message { message }))?;
    if let LogRecord::Message {
        message: Message::User(prompt),
    } = &mut record
    {
        if prompt.context.is_none() && prompt.content.contains("<attached_file ") {
            restore_legacy_files(prompt);
        }
    }
    Ok(record)
}

pub(crate) fn mention_paths(prompt: &str) -> impl Iterator<Item = &str> {
    prompt.split_whitespace().filter_map(|token| {
        let path = token
            .strip_prefix('@')?
            .trim_end_matches([',', '.', ';', ':', ')', ']']);
        (!path.is_empty()).then_some(path)
    })
}

// Older logs stored /attach blocks before the prompt and @file blocks after it.
fn restore_legacy_files(prompt: &mut UserPrompt) {
    fn block(text: &str) -> Option<(&str, &str, &str)> {
        let (path, rest) = text
            .strip_prefix("<attached_file path=\"")?
            .split_once("\">\n")?;
        let (body, tail) = rest.split_once("\n</attached_file>\n")?;
        Some((path, body, tail))
    }

    let mut text = prompt.content.as_str();
    let mut context = PromptContext::default();
    while let Some((path, body, tail)) = block(text) {
        let Some(rest) = tail.strip_prefix('\n') else {
            break;
        };
        context.attachments.push((path.to_owned(), body.to_owned()));
        text = rest;
    }
    if let Some(index) = text.find("\n\n<attached_file path=\"") {
        let original = &text[..index];
        let paths: HashSet<_> = mention_paths(original)
            .map(|path| path.replace('\\', "/").trim_start_matches("./").to_owned())
            .collect();
        let mut suffix = &text[index + 2..];
        while let Some((path, body, rest)) = block(suffix) {
            if !paths.contains(path) {
                break;
            }
            context.mentions.push((path.to_owned(), body.to_owned()));
            suffix = rest;
        }
        if suffix.is_empty() {
            text = original;
        } else {
            context.mentions.clear();
        }
    }
    if !context.attachments.is_empty() || !context.mentions.is_empty() {
        prompt.content = text.to_owned();
        prompt.context = Some(context);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionSummary {
    pub id: String,
    pub path: PathBuf,
    pub created_at: u64,
    pub workspace: Option<String>,
    pub model: Option<String>,
    pub mode: Option<AgentMode>,
    pub message_count: usize,
    pub preview: String,
}

#[derive(Clone, Debug, Default)]
struct PersistenceStatus {
    active_error: Option<String>,
    pending_warning: Option<String>,
    last_reported: Option<String>,
}

impl PersistenceStatus {
    fn record_failure(&mut self, key: String, message: String) {
        self.active_error = Some(message.clone());
        if self.last_reported.as_deref() != Some(key.as_str()) {
            self.last_reported = Some(key);
            self.pending_warning = Some(message);
        }
    }

    fn take_warning(&mut self) -> Option<String> {
        self.pending_warning.take()
    }

    fn clear(&mut self) {
        self.active_error = None;
        self.pending_warning = None;
        self.last_reported = None;
    }
}

#[derive(Clone, Debug)]
struct SessionPersistence {
    dir: PathBuf,
    path: Option<PathBuf>,
    workspace: Option<PathBuf>,
    model: Option<String>,
    mode: AgentMode,
    disk_message_count: usize,
}

pub struct Session {
    pub history: Vec<Message>,
    pub tools: ToolRegistry,
    mode: AgentMode,
    extra_system_context: Option<String>,
    approved_patterns: HashSet<String>,
    last_usage: Option<(usize, usize)>,
    compacted_prefix_end: usize,
    persistence: Option<SessionPersistence>,
    persistence_status: PersistenceStatus,
}

impl Session {
    pub fn new(system_prompt: impl Into<String>, tools: ToolRegistry) -> Self {
        let system_prompt = system_prompt.into();
        let history = if system_prompt.is_empty() {
            Vec::new()
        } else {
            vec![Message::System {
                content: system_prompt,
            }]
        };
        Self {
            history,
            tools,
            mode: AgentMode::Agent,
            extra_system_context: None,
            approved_patterns: HashSet::new(),
            last_usage: None,
            compacted_prefix_end: 0,
            persistence: None,
            persistence_status: PersistenceStatus::default(),
        }
    }

    pub fn with_extra_system_context(mut self, context: Option<String>) -> Self {
        self.extra_system_context = context.filter(|c| !c.trim().is_empty());
        self
    }

    pub fn set_extra_system_context(&mut self, context: Option<String>) {
        self.extra_system_context = context.filter(|c| !c.trim().is_empty());
        self.last_usage = None;
    }

    /// Inject system context and file snapshots only into the model-facing messages.
    pub fn request_messages(&self) -> Cow<'_, [Message]> {
        let extra = self
            .extra_system_context
            .as_deref()
            .filter(|s| !s.is_empty());
        if extra.is_none()
            && !self
                .history
                .iter()
                .any(|m| matches!(m, Message::User(p) if p.context.is_some()))
        {
            return Cow::Borrowed(&self.history);
        }
        let mut messages: Vec<_> = self
            .history
            .iter()
            .map(|message| match message {
                Message::User(prompt) => Message::User(prompt.model_content().into_owned().into()),
                other => other.clone(),
            })
            .collect();
        let Some(extra) = extra else {
            return Cow::Owned(messages);
        };
        if let Some(Message::System { content }) = messages.first_mut() {
            if content.is_empty() {
                *content = extra.to_owned();
            } else {
                content.push_str("\n\n");
                content.push_str(extra);
            }
        } else {
            messages.insert(
                0,
                Message::System {
                    content: extra.to_owned(),
                },
            );
        }
        Cow::Owned(messages)
    }

    pub fn with_mode(mut self, mode: AgentMode) -> Self {
        self.mode = mode;
        if let Some(persistence) = &mut self.persistence {
            persistence.mode = mode;
        }
        self
    }

    pub fn mode(&self) -> AgentMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: AgentMode) {
        if self.mode == mode {
            return;
        }
        self.mode = mode;
        if let Some(persistence) = &mut self.persistence {
            persistence.mode = mode;
            if let Some(path) = &persistence.path {
                if let Err(error) = append_record(path, &LogRecord::Mode { mode }) {
                    let message = format_persistence_warning(&error);
                    let key = persistence_error_key("append", path, &error);
                    self.persistence_status.record_failure(key, message);
                }
            }
        }
    }

    pub fn system_prompt(&self) -> Option<&str> {
        match self.history.first() {
            Some(Message::System { content }) => Some(content.as_str()),
            _ => None,
        }
    }

    pub fn set_system_prompt(&mut self, prompt: impl Into<String>) {
        let prompt = prompt.into();
        let had_system = matches!(self.history.first(), Some(Message::System { .. }));
        if prompt.is_empty() {
            if had_system {
                self.history.remove(0);
            }
        } else if let Some(Message::System { content }) = self.history.first_mut() {
            *content = prompt.clone();
        } else {
            self.history.insert(
                0,
                Message::System {
                    content: prompt.clone(),
                },
            );
        }
        let has_system = matches!(self.history.first(), Some(Message::System { .. }));
        if !had_system && has_system && self.compacted_prefix_end > 0 {
            self.compacted_prefix_end += 1;
        } else if had_system && !has_system {
            self.compacted_prefix_end = self.compacted_prefix_end.saturating_sub(1);
        }
        self.last_usage = None;
        if let Some(persistence) = &mut self.persistence {
            if let Some(path) = &persistence.path {
                match append_record(path, &LogRecord::SystemPrompt { content: prompt }) {
                    Ok(()) => {
                        if !had_system && has_system {
                            persistence.disk_message_count += 1;
                        } else if had_system && !has_system {
                            persistence.disk_message_count =
                                persistence.disk_message_count.saturating_sub(1);
                        }
                    }
                    Err(error) => {
                        let message = format_persistence_warning(&error);
                        let key = persistence_error_key("append", path, &error);
                        self.persistence_status.record_failure(key, message);
                    }
                }
            }
        }
    }

    /// Updates the system prompt to `mode`'s default if the current prompt is empty or
    /// still one of the built-in default/preset prompts.
    pub fn sync_default_system_prompt(&mut self, mode: AgentMode) -> bool {
        let current = self.system_prompt().unwrap_or("");
        let is_builtin = current.is_empty()
            || current == DEFAULT_AGENT_SYSTEM_PROMPT
            || current == DEFAULT_CHAT_SYSTEM_PROMPT
            || builtin_presets()
                .values()
                .any(|preset| preset.system_prompt == current);
        if is_builtin {
            self.set_system_prompt(mode.default_system_prompt());
            true
        } else {
            false
        }
    }

    pub(crate) fn apply_compaction(
        &mut self,
        system_end: usize,
        split_idx: usize,
        replacement: Vec<Message>,
    ) {
        let replacement_len = replacement.len();
        self.history.splice(system_end..split_idx, replacement);
        self.compacted_prefix_end = system_end + replacement_len;
        self.reset_usage();
    }

    /// Drops the trailing assistant/tool steps back to the most recent user message
    /// (keeping that user message) and returns its text so a turn can be retried.
    pub fn prepare_retry(&mut self) -> Option<String> {
        let search_start = self.compacted_prefix_end.min(self.history.len());
        let rel_idx = self.history[search_start..]
            .iter()
            .rposition(|m| matches!(m, Message::User(_)))?;
        let last_user_idx = search_start + rel_idx;
        if last_user_idx + 1 >= self.history.len() {
            return None;
        }
        let prompt = match &self.history[last_user_idx] {
            Message::User(prompt) => prompt.content.clone(),
            _ => return None,
        };
        let dropped = self.history.len() - (last_user_idx + 1);
        self.history.truncate(last_user_idx + 1);
        self.last_usage = None;
        self.record_rewind_dropped(dropped);
        Some(prompt)
    }

    /// Removes the most recent user turn (that user message and everything after it)
    /// and returns the original input and any file snapshots.
    pub fn rewind_last_user_turn(&mut self) -> Option<UserPrompt> {
        let search_start = self.compacted_prefix_end.min(self.history.len());
        let rel_idx = self.history[search_start..]
            .iter()
            .rposition(|m| matches!(m, Message::User(_)))?;
        let last_user_idx = search_start + rel_idx;
        let dropped = self.history.len() - last_user_idx;
        let Some(Message::User(prompt)) = self.history.drain(last_user_idx..).next() else {
            unreachable!("the last user message was located above")
        };
        self.last_usage = None;
        self.record_rewind_dropped(dropped);
        Some(prompt)
    }

    fn record_rewind_dropped(&mut self, dropped: usize) {
        if let Some(persistence) = &mut self.persistence {
            if let Some(path) = &persistence.path {
                let keep = persistence.disk_message_count.saturating_sub(dropped);
                match append_record(path, &LogRecord::Rewind { keep }) {
                    Ok(()) => persistence.disk_message_count = keep,
                    Err(error) => {
                        let message = format_persistence_warning(&error);
                        let key = persistence_error_key("append", path, &error);
                        self.persistence_status.record_failure(key, message);
                    }
                }
            }
        }
    }

    /// Enables append-only JSONL logging into `dir` once conversation turns begin.
    pub fn with_persistence(
        mut self,
        dir: PathBuf,
        workspace: Option<PathBuf>,
        model: Option<String>,
    ) -> Self {
        self.persistence = Some(SessionPersistence {
            dir,
            path: None,
            workspace,
            model,
            mode: self.mode,
            disk_message_count: 0,
        });
        self
    }

    /// Records that session persistence could not be initialized while continuing in memory.
    pub fn with_persistence_unavailable(mut self, reason: impl Into<String>) -> Self {
        let message = format!(
            "Session persistence unavailable (continuing in memory): {}",
            reason.into()
        );
        self.persistence_status
            .record_failure(message.clone(), message);
        self
    }

    pub fn persistence_error(&self) -> Option<&str> {
        self.persistence_status.active_error.as_deref()
    }

    pub fn take_persistence_warning(&mut self) -> Option<String> {
        self.persistence_status.take_warning()
    }

    /// Reloads a prior `.jsonl` session and continues appending new messages to it.
    pub fn load(
        path: &Path,
        tools: ToolRegistry,
        fallback_system_prompt: Option<&str>,
    ) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("cannot open session file {}", path.display()))?;
        let reader = BufReader::new(file);
        let mut history = Vec::new();
        let mut workspace = None;
        let mut model = None;
        let mut mode = AgentMode::Agent;

        for (index, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("cannot read session line {}", index + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record = parse_log_record(trimmed).with_context(|| {
                format!(
                    "invalid JSONL record at {} line {}",
                    path.display(),
                    index + 1
                )
            })?;
            match record {
                LogRecord::Meta {
                    workspace: ws,
                    model: m,
                    mode: md,
                    ..
                } => {
                    if workspace.is_none() {
                        workspace = ws.map(PathBuf::from);
                    }
                    if model.is_none() {
                        model = m;
                    }
                    if let Some(md) = md {
                        mode = md;
                    }
                }
                LogRecord::Message { message } => history.push(message),
                LogRecord::Mode { mode: md } => mode = md,
                LogRecord::SystemPrompt { content } => {
                    if content.is_empty() {
                        if matches!(history.first(), Some(Message::System { .. })) {
                            history.remove(0);
                        }
                    } else if let Some(Message::System { content: existing }) = history.first_mut()
                    {
                        *existing = content;
                    } else {
                        history.insert(0, Message::System { content });
                    }
                }
                LogRecord::Rewind { keep } => {
                    history.truncate(keep.min(history.len()));
                }
            }
        }

        if history.is_empty() {
            if let Some(prompt) = fallback_system_prompt.filter(|p| !p.is_empty()) {
                history.push(Message::System {
                    content: prompt.to_owned(),
                });
            }
        }

        let dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let disk_message_count = history.len();
        Ok(Self {
            history,
            tools,
            mode,
            extra_system_context: None,
            approved_patterns: HashSet::new(),
            last_usage: None,
            compacted_prefix_end: 0,
            persistence: Some(SessionPersistence {
                dir,
                path: Some(path.to_path_buf()),
                workspace,
                model,
                mode,
                disk_message_count,
            }),
            persistence_status: PersistenceStatus::default(),
        })
    }

    pub fn log_path(&self) -> Option<&Path> {
        self.persistence
            .as_ref()
            .and_then(|persistence| persistence.path.as_deref())
    }

    /// Appends a message to in-memory history and persists it to the append-only `.jsonl` log.
    pub fn push_message(&mut self, mut message: Message) {
        // Distinguish literal markup in new prompts from legacy inline attachments.
        if let Message::User(prompt) = &mut message {
            if prompt.context.is_none() && prompt.content.contains("<attached_file ") {
                prompt.context = Some(PromptContext::default());
            }
        }
        self.append_to_log(&message);
        self.history.push(message);
    }

    fn append_to_log(&mut self, message: &Message) {
        let Some(persistence) = &mut self.persistence else {
            return;
        };
        if persistence.path.is_none() {
            let (path, mut file) = match create_session_file(
                &persistence.dir,
                persistence.workspace.as_deref(),
                persistence.model.as_deref(),
                persistence.mode,
            ) {
                Ok(created) => created,
                Err(error) => {
                    let message = format_persistence_warning(&error);
                    let key = persistence_error_key("create", &persistence.dir, &error);
                    self.persistence_status.record_failure(key, message);
                    return;
                }
            };
            let mut written = 0usize;
            let mut write_error = None;
            for existing in self.history.iter().chain(std::iter::once(message)) {
                match write_record(
                    &mut file,
                    &LogRecord::Message {
                        message: existing.clone(),
                    },
                )
                .with_context(|| format!("cannot write session file {}", path.display()))
                {
                    Ok(()) => written += 1,
                    Err(error) => {
                        write_error = Some(error);
                        break;
                    }
                }
            }
            persistence.path = Some(path);
            persistence.disk_message_count = written;
            if let Some(error) = write_error {
                let message = format_persistence_warning(&error);
                let key = persistence_error_key(
                    "append",
                    persistence.path.as_deref().unwrap_or(&persistence.dir),
                    &error,
                );
                self.persistence_status.record_failure(key, message);
            } else {
                self.persistence_status.clear();
            }
            return;
        }
        if let Some(path) = &persistence.path {
            match append_record(
                path,
                &LogRecord::Message {
                    message: message.clone(),
                },
            ) {
                Ok(()) => persistence.disk_message_count += 1,
                Err(error) => {
                    let message = format_persistence_warning(&error);
                    let key = persistence_error_key("append", path, &error);
                    self.persistence_status.record_failure(key, message);
                }
            }
        }
    }

    pub fn is_approved(&self, pattern: &str) -> bool {
        self.approved_patterns.contains(pattern)
    }

    pub fn allow_for_session(&mut self, pattern: impl Into<String>) {
        self.approved_patterns.insert(pattern.into());
    }

    pub fn record_usage(&mut self, prompt_tokens: usize, completion_tokens: Option<usize>) {
        let total = prompt_tokens.saturating_add(completion_tokens.unwrap_or(0));
        self.last_usage = Some((total, self.history.len()));
    }

    pub fn reset_usage(&mut self) {
        self.last_usage = None;
    }

    pub fn current_tokens(&self) -> usize {
        match self.last_usage {
            Some((tokens, count)) if count <= self.history.len() => {
                tokens.saturating_add(estimate_tokens(&self.history[count..]))
            }
            _ => {
                let base = estimate_tokens(&self.history);
                let extra = self
                    .extra_system_context
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map_or(0, |s| {
                        ((s.chars().count() as f64) / CHARS_PER_TOKEN).ceil() as usize
                    });
                base.saturating_add(extra)
            }
        }
    }

    /// Forgets the conversation but keeps the system prompt.
    pub fn clear(&mut self) {
        let keep = usize::from(matches!(self.history.first(), Some(Message::System { .. })));
        self.history.truncate(keep);
        self.approved_patterns.clear();
        self.last_usage = None;
        self.compacted_prefix_end = 0;
        if let Some(persistence) = &mut self.persistence {
            persistence.path = None;
            persistence.disk_message_count = 0;
            self.persistence_status.clear();
        }
    }

    /// Once history exceeds `budget` bytes, shrinks it to three quarters of the budget: older
    /// tool results are elided first, then the oldest whole turns are dropped. The system prompt
    /// and the current turn are kept. Shrinking below the budget means trims happen rarely,
    /// which keeps the prompt prefix stable for server-side caching.
    pub fn fit_history(&mut self, budget: usize) {
        let mut total: usize = self.history.iter().map(message_bytes).sum();
        if total <= budget {
            return;
        }
        self.last_usage = None;
        let target = budget / 4 * 3;
        // Results after the latest assistant message have not been read by the model yet.
        let unread = self
            .history
            .iter()
            .rposition(|message| matches!(message, Message::Assistant { .. }))
            .unwrap_or(0);
        for message in &mut self.history[..unread] {
            if total <= target {
                return;
            }
            if let Message::Tool { content, .. } = message {
                if content.len() > ELIDED.len() {
                    total -= content.len() - ELIDED.len();
                    ELIDED.clone_into(content);
                }
            }
        }
        let is_user = |message: &Message| matches!(message, Message::User(_));
        while total > target {
            let Some(start) = self.history.iter().position(is_user) else {
                return;
            };
            let Some(length) = self.history[start + 1..].iter().position(is_user) else {
                return;
            };
            let dropped_len = length + 1;
            let dropped = self.history.drain(start..=start + length);
            total -= dropped.as_slice().iter().map(message_bytes).sum::<usize>();
            if start < self.compacted_prefix_end {
                self.compacted_prefix_end = self
                    .compacted_prefix_end
                    .saturating_sub(dropped_len)
                    .max(start);
            }
        }
    }
}

pub fn estimate_tokens(messages: &[Message]) -> usize {
    let chars: usize = messages.iter().map(message_chars).sum();
    if chars == 0 {
        0
    } else {
        (chars as f64 / CHARS_PER_TOKEN).ceil() as usize
    }
}

pub fn message_chars(message: &Message) -> usize {
    16 + match message {
        Message::System { content } => content.chars().count(),
        Message::User(prompt) => prompt.model_content().chars().count(),
        Message::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            content.as_ref().map_or(0, |s| s.chars().count())
                + reasoning_content.as_ref().map_or(0, |s| s.chars().count())
                + tool_calls
                    .iter()
                    .map(|call| {
                        16 + call.id.chars().count()
                            + call.function.name.chars().count()
                            + call.function.arguments.chars().count()
                    })
                    .sum::<usize>()
        }
        Message::Tool {
            tool_call_id,
            content,
        } => tool_call_id.chars().count() + content.chars().count(),
    }
}

pub fn default_sessions_dir() -> Option<PathBuf> {
    default_sessions_dir_with(|name| env::var_os(name))
}

fn default_sessions_dir_with(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    #[cfg(windows)]
    let base = var("LOCALAPPDATA")
        .or_else(|| var("APPDATA"))
        .map(PathBuf::from);
    #[cfg(not(windows))]
    let base = var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".local").join("share")));
    base.filter(|base| base.is_absolute())
        .map(|base| base.join("cypher").join("sessions"))
}

pub fn list_sessions(dir: &Path) -> Result<Vec<SessionSummary>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut summaries = Vec::new();
    for entry in fs::read_dir(dir)
        .with_context(|| format!("cannot read sessions directory {}", dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("jsonl") || !path.is_file() {
            continue;
        }
        if let Ok(summary) = summarize_session(&path) {
            summaries.push(summary);
        }
    }
    summaries.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    Ok(summaries)
}

pub fn resolve_session_path(dir: &Path, target: Option<&str>) -> Result<PathBuf> {
    let target = target.map(str::trim).filter(|value| !value.is_empty());
    match target {
        None | Some("latest") => {
            let sessions = list_sessions(dir)?;
            sessions
                .into_iter()
                .next()
                .map(|summary| summary.path)
                .ok_or_else(|| anyhow!("no saved sessions found in {}", dir.display()))
        }
        Some(spec) => {
            let candidate = Path::new(spec);
            if candidate.is_file() {
                return Ok(candidate.to_path_buf());
            }
            if spec.contains('/') || spec.contains('\\') || spec.ends_with(".jsonl") {
                let in_dir = dir.join(candidate);
                if in_dir.is_file() {
                    return Ok(in_dir);
                }
                bail!("session file not found: {spec}");
            }
            let sessions = list_sessions(dir)?;
            if let Some(exact) = sessions.iter().find(|s| s.id == spec) {
                return Ok(exact.path.clone());
            }
            let matches: Vec<_> = sessions
                .into_iter()
                .filter(|s| s.id.starts_with(spec))
                .collect();
            match matches.len() {
                0 => bail!("no session matching '{spec}' in {}", dir.display()),
                1 => Ok(matches.into_iter().next().unwrap().path),
                _ => bail!("ambiguous session ID '{spec}'; pass a longer prefix or path"),
            }
        }
    }
}

fn summarize_session(path: &Path) -> Result<SessionSummary> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let fallback_id = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("session")
        .to_owned();
    let mut id = fallback_id;
    let mut created_at = fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut workspace = None;
    let mut model = None;
    let mut mode = None;
    let mut message_count = 0usize;
    let mut preview = String::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(record) = parse_log_record(trimmed) {
            match record {
                LogRecord::Meta {
                    id: meta_id,
                    created_at: ts,
                    workspace: ws,
                    model: m,
                    mode: md,
                } => {
                    id = meta_id;
                    if ts > 0 {
                        created_at = ts;
                    }
                    workspace = ws;
                    model = m;
                    if md.is_some() {
                        mode = md;
                    }
                }
                LogRecord::Message { message } => {
                    message_count += 1;
                    if preview.is_empty() {
                        if let Message::User(prompt) = message {
                            preview = preview_text(&prompt.content);
                        }
                    }
                }
                LogRecord::Mode { mode: md } => mode = Some(md),
                LogRecord::SystemPrompt { .. } => {}
                LogRecord::Rewind { keep } => {
                    message_count = message_count.min(keep);
                }
            }
        }
    }

    Ok(SessionSummary {
        id,
        path: path.to_path_buf(),
        created_at,
        workspace,
        model,
        mode,
        message_count,
        preview,
    })
}

fn preview_text(text: &str) -> String {
    let single = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(60).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn create_session_file(
    dir: &Path,
    workspace: Option<&Path>,
    model: Option<&str>,
    mode: AgentMode,
) -> Result<(PathBuf, File)> {
    ensure_private_dir(dir)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let stamp = format_utc_stamp(now);
    let pid = std::process::id();

    for attempt in 0..100u64 {
        let seq = NEXT_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
        let id = if attempt == 0 && seq == 0 {
            stamp.clone()
        } else {
            format!("{stamp}-{pid}-{seq}")
        };
        let path = dir.join(format!("{id}.jsonl"));
        match create_private_file(&path) {
            Ok(mut file) => {
                let meta = LogRecord::Meta {
                    id,
                    created_at: now,
                    workspace: workspace.map(|p| p.display().to_string()),
                    model: model.map(str::to_owned),
                    mode: Some(mode),
                };
                write_record(&mut file, &meta)
                    .with_context(|| format!("cannot write session file {}", path.display()))?;
                return Ok((path, file));
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cannot create session file {}", path.display()));
            }
        }
    }
    bail!(
        "could not allocate a unique session file in {}",
        dir.display()
    )
}

fn ensure_private_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        if !dir.exists() {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .with_context(|| format!("cannot create sessions directory {}", dir.display()))?;
        }
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
            .with_context(|| format!("cannot create sessions directory {}", dir.display()))?;
    }
    Ok(())
}

fn create_private_file(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn open_append_private(path: &Path) -> std::io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

fn format_persistence_warning(error: &anyhow::Error) -> String {
    format!("Session persistence failed (continuing in memory): {error:#}")
}

fn persistence_error_key(op: &str, target: &Path, error: &anyhow::Error) -> String {
    format!("{op}:{}:{}", target.display(), error.root_cause())
}

fn append_record(path: &Path, record: &LogRecord) -> Result<()> {
    let mut file = open_append_private(path)
        .with_context(|| format!("cannot open session file {}", path.display()))?;
    write_record(&mut file, record)
        .with_context(|| format!("cannot write session file {}", path.display()))?;
    Ok(())
}

fn write_record(file: &mut File, record: &LogRecord) -> Result<()> {
    serde_json::to_writer(&mut *file, record)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

fn format_utc_stamp(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = (unix_secs % 86_400) as u32;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil_from_days algorithm (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

fn message_bytes(message: &Message) -> usize {
    FRAMING_BYTES
        + match message {
            Message::System { content } => content.len(),
            Message::User(prompt) => prompt.model_content().len(),
            Message::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                content.as_ref().map_or(0, String::len)
                    + reasoning_content.as_ref().map_or(0, String::len)
                    + tool_calls
                        .iter()
                        .map(|call| {
                            FRAMING_BYTES
                                + call.id.len()
                                + call.function.name.len()
                                + call.function.arguments.len()
                        })
                        .sum::<usize>()
            }
            Message::Tool {
                tool_call_id,
                content,
            } => tool_call_id.len() + content.len(),
        }
}

#[cfg(test)]
mod tests {
    use super::{
        default_sessions_dir_with, estimate_tokens, format_utc_stamp, list_sessions, message_bytes,
        resolve_session_path, Session, ELIDED,
    };
    use crate::llm::{Message, ToolCall};
    use crate::test_support::TempWorkspace;
    use crate::tools::ToolRegistry;
    use std::fs;
    use std::path::PathBuf;

    fn total(session: &Session) -> usize {
        session.history.iter().map(message_bytes).sum()
    }

    fn tool_turn(prompt: &str, id: &str, output: &str) -> [Message; 3] {
        [
            Message::User(prompt.into()),
            Message::Assistant {
                content: None,
                reasoning_content: None,
                tool_calls: vec![ToolCall::new(id.into(), "tool".into(), "{}".into())],
            },
            Message::Tool {
                tool_call_id: id.into(),
                content: output.into(),
            },
        ]
    }

    #[test]
    fn fitting_elides_read_tool_results_before_dropping_turns() {
        let output = "x".repeat(1000);
        let mut session = Session::new("system", ToolRegistry::default());
        session.history.extend(tool_turn("first", "a", &output));
        session.history.push(Message::Assistant {
            content: Some("done".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        session.history.extend(tool_turn("second", "b", &output));
        let full = session.history.clone();

        session.fit_history(total(&session));
        assert_eq!(session.history, full);

        session.fit_history(total(&session) - 1);
        assert_eq!(session.history.len(), full.len());
        assert!(matches!(&session.history[3], Message::Tool { content, .. } if content == ELIDED));
        assert_eq!(session.history[7], full[7], "unread results are kept");

        let budget = total(&session) - 1;
        session.fit_history(budget);
        assert_eq!(session.history[..], [&full[..1], &full[5..]].concat()[..]);
        assert!(
            total(&session) > budget / 4 * 3,
            "the current turn is never dropped"
        );
    }

    #[test]
    fn clear_keeps_only_the_system_prompt() {
        for prompt in ["system", ""] {
            let mut session = Session::new(prompt, ToolRegistry::default());
            session.history.push(Message::User("hi".into()));
            session.clear();
            let expected: Vec<_> = Session::new(prompt, ToolRegistry::default()).history;
            assert_eq!(session.history, expected);
        }
    }

    #[test]
    fn legacy_expanded_prompts_restore_without_changing_the_model_input() {
        let temp = TempWorkspace::new();
        let path = temp.0.join("old.jsonl");
        let original = "Check @one and @two";
        let expanded = format!("<attached_file path=\"notes\">\nreference\n</attached_file>\n\n{original}\n\n<attached_file path=\"one\">\na\n</attached_file>\n<attached_file path=\"two\">\nb\n</attached_file>\n");
        let message = serde_json::json!({"role":"user","content":expanded});
        for record in [
            message.clone(),
            serde_json::json!({"type":"message","message":message}),
        ] {
            fs::write(&path, record.to_string()).unwrap();
            let mut session = Session::load(&path, ToolRegistry::default(), None).unwrap();
            assert_eq!(
                serde_json::to_value(&session.request_messages()[0]).unwrap(),
                message
            );
            assert_eq!(
                estimate_tokens(&session.history),
                estimate_tokens(&session.request_messages())
            );
            assert_eq!(
                message_bytes(&session.history[0]),
                message_bytes(&session.request_messages()[0])
            );
            let prompt = session.rewind_last_user_turn().unwrap();
            assert_eq!(prompt.content, original);
            let context = prompt.context.unwrap();
            assert_eq!(context.attachments, [("notes".into(), "reference".into())]);
            assert_eq!(context.mentions.len(), 2);
        }
    }

    #[test]
    fn literal_attachment_markup_in_new_prompts_survives_resume() {
        let temp = TempWorkspace::new();
        let mut session =
            Session::new("", ToolRegistry::default()).with_persistence(temp.0.clone(), None, None);
        let literal =
            "<attached_file path=\"example\">\ntext\n</attached_file>\n\nExplain this format";
        session.push_message(Message::User(literal.into()));
        let mut loaded =
            Session::load(session.log_path().unwrap(), ToolRegistry::default(), None).unwrap();
        assert_eq!(loaded.rewind_last_user_turn().unwrap().content, literal);
    }

    #[test]
    fn persists_uncompacted_jsonl_with_private_permissions_and_resumes() {
        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session = Session::new("system", ToolRegistry::default()).with_persistence(
            sessions_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        assert!(session.log_path().is_none());

        session.push_message(Message::User("first task".into()));
        session.push_message(Message::Assistant {
            content: Some("working".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        let path = session
            .log_path()
            .expect("session file created")
            .to_path_buf();
        assert!(path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Mutating history in memory via fit_history must not alter the on-disk log.
        session.push_message(Message::User("second task".into()));
        session.push_message(Message::Assistant {
            content: Some("done".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        let disk_before = fs::read_to_string(&path).unwrap();
        session.fit_history(100);
        let disk_after = fs::read_to_string(&path).unwrap();
        assert_eq!(disk_before, disk_after);

        let listed = list_sessions(&sessions_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].preview, "first task");
        assert_eq!(listed[0].message_count, 5);

        let resolved_latest = resolve_session_path(&sessions_dir, None).unwrap();
        assert_eq!(resolved_latest, path);
        let resolved_id = resolve_session_path(&sessions_dir, Some(&listed[0].id)).unwrap();
        assert_eq!(resolved_id, path);

        let mut resumed = Session::load(&path, ToolRegistry::default(), None).unwrap();
        assert_eq!(resumed.history.len(), 5);
        resumed.push_message(Message::User("follow up".into()));
        let reloaded = Session::load(&path, ToolRegistry::default(), None).unwrap();
        assert_eq!(reloaded.history.len(), 6);
        assert_eq!(
            reloaded.history.last().unwrap(),
            &Message::User("follow up".into())
        );

        // Clearing rotates away from the old file so its log stays intact.
        resumed.clear();
        assert!(resumed.log_path().is_none());
        resumed.push_message(Message::User("fresh".into()));
        assert_ne!(resumed.log_path().unwrap(), path);
        assert_eq!(list_sessions(&sessions_dir).unwrap().len(), 2);
    }

    #[test]
    fn tracks_reported_and_estimated_tokens() {
        let mut session = Session::new("sys", ToolRegistry::default());
        assert!(estimate_tokens(&session.history) > 0);
        session.push_message(Message::User("a".repeat(350).into()));
        assert!(session.current_tokens() >= 100);
        session.record_usage(500, Some(25));
        assert_eq!(session.current_tokens(), 525);
        session.push_message(Message::User("b".repeat(70).into()));
        assert!(session.current_tokens() > 525);
    }

    #[test]
    fn resolves_default_sessions_dir_and_formats_utc_stamp() {
        #[cfg(not(windows))]
        {
            let dir = default_sessions_dir_with(|key| match key {
                "HOME" => Some("/home/alice".into()),
                _ => None,
            })
            .unwrap();
            assert_eq!(
                dir,
                PathBuf::from("/home/alice/.local/share/cypher/sessions")
            );
        }
        assert_eq!(format_utc_stamp(0), "19700101T000000Z");
        assert_eq!(format_utc_stamp(1_700_000_000), "20231114T221320Z");
    }

    #[test]
    fn request_messages_injects_extra_context_without_altering_history() {
        use crate::config::{AgentMode, DEFAULT_AGENT_SYSTEM_PROMPT, DEFAULT_CHAT_SYSTEM_PROMPT};

        let mut session = Session::new(DEFAULT_AGENT_SYSTEM_PROMPT, ToolRegistry::default())
            .with_extra_system_context(Some(
                "<environment_context>\nos: test\n</environment_context>".into(),
            ));
        session.push_message(Message::User("hello".into()));

        assert_eq!(session.system_prompt(), Some(DEFAULT_AGENT_SYSTEM_PROMPT));
        assert!(session.sync_default_system_prompt(AgentMode::Chat));
        assert_eq!(session.system_prompt(), Some(DEFAULT_CHAT_SYSTEM_PROMPT));

        let req = session.request_messages();
        assert!(matches!(
            &req[0],
            Message::System { content }
                if content.starts_with(DEFAULT_CHAT_SYSTEM_PROMPT)
                    && content.contains("<environment_context>")
        ));
        assert_eq!(req.len(), 2);
    }

    #[test]
    fn rewind_after_fit_history_preserves_untrimmed_disk_log() {
        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir,
            Some(temp.0.clone()),
            Some("local".into()),
        );
        let out1 = "a".repeat(500);
        let out2 = "b".repeat(500);
        for (prompt, id, output, reply) in [
            ("turn 1", "c1", out1.as_str(), "done 1"),
            ("turn 2", "c2", out2.as_str(), "done 2"),
            ("turn 3", "c3", "ok", "done 3"),
        ] {
            for msg in tool_turn(prompt, id, output) {
                session.push_message(msg);
            }
            session.push_message(Message::Assistant {
                content: Some(reply.into()),
                reasoning_content: None,
                tool_calls: vec![],
            });
        }
        let path = session.log_path().unwrap().to_path_buf();

        // Trim turn 1 in memory only.
        session.fit_history(800);
        assert!(session
            .history
            .iter()
            .all(|m| !matches!(m, Message::User(p) if p.content == "turn 1")));

        assert_eq!(session.prepare_retry().as_deref(), Some("turn 3"));
        assert_eq!(session.rewind_last_user_turn().unwrap().content, "turn 3");

        let reloaded = Session::load(&path, ToolRegistry::default(), None).unwrap();
        let user_prompts: Vec<&str> = reloaded
            .history
            .iter()
            .filter_map(|m| match m {
                Message::User(prompt) => Some(prompt.content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(user_prompts, vec!["turn 1", "turn 2"]);
        assert!(matches!(
            reloaded.history.last(),
            Some(Message::Assistant { content: Some(reply), .. }) if reply == "done 2"
        ));
    }

    #[test]
    fn blocked_sessions_dir_warns_deduplicates_and_recovers_on_subsequent_write() {
        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions-blocker");
        fs::write(&sessions_dir, "not a directory").unwrap();

        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        session.push_message(Message::User("first".into()));
        assert!(session.log_path().is_none());
        assert_eq!(session.history.len(), 2);
        let warning = session
            .take_persistence_warning()
            .expect("initial failure should emit a warning");
        assert!(warning.contains("Session persistence failed"), "{warning}");
        assert!(session.persistence_error().is_some());

        // Identical repeat failure should not re-emit a warning while staying in error state.
        session.push_message(Message::Assistant {
            content: Some("reply".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        assert!(session.take_persistence_warning().is_none());
        assert!(session.persistence_error().is_some());
        assert_eq!(session.history.len(), 3);

        // Removing the blocker allows subsequent writes to recover and flush full history.
        fs::remove_file(&sessions_dir).unwrap();
        session.push_message(Message::User("second".into()));
        let path = session
            .log_path()
            .expect("recovered session log")
            .to_path_buf();
        assert!(session.persistence_error().is_none());
        assert!(session.take_persistence_warning().is_none());
        let reloaded = Session::load(&path, ToolRegistry::default(), None).unwrap();
        assert_eq!(reloaded.history.len(), 4);
    }

    #[test]
    fn mutation_and_append_failures_preserve_disk_count_and_clear_semantics() {
        use crate::config::AgentMode;

        let temp = TempWorkspace::new();
        let sessions_dir = temp.0.join("sessions");
        let mut session = Session::new("sys", ToolRegistry::default()).with_persistence(
            sessions_dir.clone(),
            Some(temp.0.clone()),
            Some("local".into()),
        );
        session.push_message(Message::User("first".into()));
        session.push_message(Message::Assistant {
            content: Some("answer".into()),
            reasoning_content: None,
            tool_calls: vec![],
        });
        let path = session.log_path().unwrap().to_path_buf();
        let initial_disk_count = session.persistence.as_ref().unwrap().disk_message_count;

        // Replace the log file with a directory so every open_append_private call fails.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();

        session.push_message(Message::User("second".into()));
        assert!(session.take_persistence_warning().is_some());
        assert_eq!(
            session.persistence.as_ref().unwrap().disk_message_count,
            initial_disk_count
        );

        session.set_mode(AgentMode::Chat);
        assert_eq!(session.mode(), AgentMode::Chat);
        assert!(session.persistence_error().is_some());

        session.set_system_prompt("new sys");
        assert_eq!(session.system_prompt(), Some("new sys"));
        assert_eq!(
            session.persistence.as_ref().unwrap().disk_message_count,
            initial_disk_count
        );

        assert_eq!(session.rewind_last_user_turn().unwrap().content, "second");
        assert_eq!(session.prepare_retry().as_deref(), Some("first"));
        assert_eq!(session.rewind_last_user_turn().unwrap().content, "first");
        assert_eq!(
            session.persistence.as_ref().unwrap().disk_message_count,
            initial_disk_count
        );

        // Clearing resets failure state when persistence is configured.
        session.clear();
        assert!(session.log_path().is_none());
        assert!(session.persistence_error().is_none());
        assert!(session.take_persistence_warning().is_none());

        // Unavailable persistence without a configured directory stays active across clear().
        let mut unavailable = Session::new("sys", ToolRegistry::default())
            .with_persistence_unavailable("cannot determine sessions directory");
        assert!(unavailable.persistence_error().is_some());
        unavailable.clear();
        assert!(unavailable.persistence_error().is_some());
        let warning = unavailable
            .take_persistence_warning()
            .expect("unavailable warning should remain queued");
        assert!(warning.contains("cannot determine sessions directory"));
    }
}
