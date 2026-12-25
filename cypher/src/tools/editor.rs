use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use similar::TextDiff;

use super::{Tool, ToolContext, ToolDefinition, ToolError, ToolResponse};
use crate::config::SandboxMode;
use crate::workspace::Workspace;

static NEXT_REPLACEMENT: AtomicU64 = AtomicU64::new(0);

const MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
// Unchanged lines shown on each side of an edit.
const SNIPPET_CONTEXT: usize = 3;

#[derive(Clone)]
pub struct Editor {
    workspace: Workspace,
    max_output_bytes: usize,
    sandbox_mode: Arc<RwLock<SandboxMode>>,
}

impl Editor {
    pub fn new(workspace: Workspace, max_output_bytes: usize) -> Self {
        Self {
            workspace,
            max_output_bytes,
            sandbox_mode: Arc::new(RwLock::new(SandboxMode::WorkspaceWrite)),
        }
    }

    pub fn with_sandbox_mode(mut self, sandbox_mode: Arc<RwLock<SandboxMode>>) -> Self {
        self.sandbox_mode = sandbox_mode;
        self
    }

    fn read_text(&self, path: &Path, allow_outside: bool) -> Result<(PathBuf, String)> {
        let path = if allow_outside {
            self.workspace.resolve_existing_unconfined(path)?
        } else {
            self.workspace.resolve_existing(path)?
        };
        let metadata =
            fs::metadata(&path).with_context(|| format!("cannot read {}", path.display()))?;
        if metadata.is_dir() {
            bail!("{} is a directory; list it with the shell", path.display());
        }
        if metadata.len() > MAX_FILE_BYTES {
            bail!(
                "file is too large for the editor ({} bytes; limit {MAX_FILE_BYTES}); use the shell",
                metadata.len()
            );
        }
        let bytes = fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
        if bytes.contains(&0) {
            bail!("binary file: editor requires UTF-8 text");
        }
        let content = String::from_utf8(bytes).context("file is not UTF-8")?;
        Ok((path, content))
    }

    fn write_replacement(&self, path: &Path, content: &str) -> Result<()> {
        let permissions = fs::metadata(path)
            .with_context(|| format!("cannot inspect {}", path.display()))?
            .permissions();
        let parent = path.parent().context("file path has no parent")?;
        let temporary = parent.join(format!(
            ".cypher-{}-{}.tmp",
            std::process::id(),
            NEXT_REPLACEMENT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(&temporary)
            .with_context(|| format!("cannot stage replacement for {}", path.display()))?;
        let result = (|| -> Result<()> {
            // Write under owner-only 0600 mode so secret files are never world-readable while staged,
            // and read-only targets (0444) remain writable before restoring their permissions.
            file.write_all(content.as_bytes())
                .context("cannot write replacement")?;
            file.set_permissions(permissions)
                .context("cannot preserve file permissions")?;
            file.sync_all().context("cannot sync replacement")?;
            drop(file);
            fs::rename(&temporary, path)
                .with_context(|| format!("cannot replace {}", path.display()))
        })();
        if result.is_err() {
            if let Ok(meta) = fs::metadata(&temporary) {
                let mut perms = meta.permissions();
                if perms.readonly() {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        perms.set_mode(perms.mode() | 0o200);
                    }
                    #[cfg(not(unix))]
                    perms.set_readonly(false);
                    let _ = fs::set_permissions(&temporary, perms);
                }
            }
            let _ = fs::remove_file(&temporary);
        }
        result
    }

    fn view(
        &self,
        path: &Path,
        range: Option<[i64; 2]>,
        allow_outside: bool,
    ) -> Result<ToolResponse> {
        let (_, content) = self.read_text(path, allow_outside)?;
        let lines: Vec<_> = content.lines().collect();
        let total = lines.len();
        let (start, end) = match range {
            None => (1, total),
            Some([start, end]) => {
                let start = usize::try_from(start)
                    .ok()
                    .filter(|start| *start >= 1)
                    .context("view_range start must be at least 1")?;
                let end = match end {
                    -1 => total,
                    end => usize::try_from(end)
                        .ok()
                        .filter(|end| *end >= start)
                        .context("view_range end must be -1 or at least the start")?,
                };
                (start, end.min(total))
            }
        };
        if total == 0 {
            return Ok(ToolResponse::success("0 lines"));
        }
        if start > total {
            bail!("view_range starts after the last line; the file has {total} lines");
        }
        let mut output = String::new();
        let mut shown = start - 1;
        for (index, line) in lines.iter().enumerate().take(end).skip(start - 1) {
            let row = format!("{}: {line}\n", index + 1);
            if output.len() + row.len() > self.max_output_bytes {
                // A line longer than the whole limit is clipped rather than never shown.
                if output.is_empty() {
                    output.push_str(clip(&row, self.max_output_bytes));
                    output.push_str(" [line clipped]\n");
                    shown = index + 1;
                }
                break;
            }
            output.push_str(&row);
            shown = index + 1;
        }
        if shown < end {
            output.push_str(&format!(
                "[showing lines {start}-{shown} of {total}; continue with view_range [{}, {end}]]\n",
                shown + 1
            ));
        }
        Ok(ToolResponse::success(output))
    }

    fn create(&self, path: &Path, file_text: &str, allow_outside: bool) -> Result<ToolResponse> {
        if file_text.contains('\0') {
            bail!("file_text must be UTF-8 text without NUL bytes");
        }
        let path = if allow_outside {
            self.workspace.resolve_new_file_unconfined(path)?
        } else {
            self.workspace.resolve_new_file(path)?
        };
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("cannot create {}", path.display()))?;
        if let Err(error) = file.write_all(file_text.as_bytes()) {
            drop(file);
            let _ = fs::remove_file(&path);
            return Err(error).context("could not write new file");
        }
        Ok(ToolResponse::success(format!(
            "Created {} ({} bytes)",
            path.display(),
            file_text.len()
        )))
    }

    fn plan_str_replace(
        &self,
        path: &Path,
        old_str: &str,
        new_str: &str,
        allow_outside: bool,
    ) -> Result<(PathBuf, usize, usize, String, String)> {
        if old_str.is_empty() || new_str.contains('\0') {
            bail!("old_str must be nonempty and new_str must be UTF-8 text without NUL bytes");
        }
        let (path, content) = self.read_text(path, allow_outside)?;
        // `view` hides CR, so try old_str with the file's line endings before the literal text.
        let normalized = normalize_newlines(old_str, &content);
        let (old, (matches, position)) = match find_matches(&content, &normalized) {
            (0, _) if normalized != old_str => (old_str, find_matches(&content, old_str)),
            found => (normalized.as_str(), found),
        };
        let (1, Some(position)) = (matches, position) else {
            bail!("expected exactly one literal match, found {matches}");
        };
        let line = content[..position]
            .bytes()
            .filter(|byte| *byte == b'\n')
            .count()
            + 1;
        let replacement = normalize_newlines(new_str, &content);
        let updated = format!(
            "{}{replacement}{}",
            &content[..position],
            &content[position + old.len()..]
        );
        let last = line + replacement.matches('\n').count();
        let diff = unified_diff(&path, &content, &updated);
        Ok((path, line, last, updated, diff))
    }

    fn str_replace(
        &self,
        path: &Path,
        old_str: &str,
        new_str: &str,
        allow_outside: bool,
    ) -> Result<ToolResponse> {
        let (path, line, last, updated, diff) =
            self.plan_str_replace(path, old_str, new_str, allow_outside)?;
        self.write_replacement(&path, &updated)?;
        Ok(ToolResponse::success(format!(
            "Replaced 1 match at line {line}.{}",
            self.snippet(&updated, line, last)
        ))
        .with_diff(diff))
    }

    fn plan_insert(
        &self,
        path: &Path,
        line: usize,
        text: &str,
        expected_before: Option<&str>,
        expected_after: Option<&str>,
        allow_outside: bool,
    ) -> Result<(PathBuf, usize, usize, String, String)> {
        if text.is_empty() || text.contains('\0') {
            bail!("insert text must be nonempty UTF-8 without NUL bytes");
        }
        let (path, content) = self.read_text(path, allow_outside)?;
        let lines: Vec<_> = content.split_inclusive('\n').collect();
        if line > lines.len() {
            bail!(
                "cannot insert after line {line}: file has {} lines",
                lines.len()
            );
        }
        let before = line.checked_sub(1).map(|index| line_text(lines[index]));
        let after = lines.get(line).map(|line| line_text(line));
        if before != expected_before || after != expected_after {
            let expect = |name: &str, actual: Option<&str>| match actual {
                Some(text) => format!("{name} = {}", Value::from(text)),
                None => format!("no {name}"),
            };
            bail!(
                "neighboring lines do not match; use {} and {}",
                expect("expected_before", before),
                expect("expected_after", after)
            );
        }
        let offset: usize = lines.iter().take(line).map(|part| part.len()).sum();
        let (prefix, suffix) = content.split_at(offset);
        let ending = line_ending(&content);
        let mut inserted = normalize_newlines(text, &content);
        if !prefix.is_empty()
            && !prefix.ends_with('\n')
            && !inserted.starts_with('\n')
            && !inserted.starts_with("\r\n")
        {
            inserted.insert_str(0, ending);
        }
        if !suffix.is_empty() && !inserted.ends_with('\n') {
            inserted.push_str(ending);
        }
        let updated = format!("{prefix}{inserted}{suffix}");
        let (first, last) = (line + 1, line + text.lines().count());
        let diff = unified_diff(&path, &content, &updated);
        Ok((path, first, last, updated, diff))
    }

    fn insert(
        &self,
        path: &Path,
        line: usize,
        text: &str,
        expected_before: Option<&str>,
        expected_after: Option<&str>,
        allow_outside: bool,
    ) -> Result<ToolResponse> {
        let (path, first, last, updated, diff) = self.plan_insert(
            path,
            line,
            text,
            expected_before,
            expected_after,
            allow_outside,
        )?;
        self.write_replacement(&path, &updated)?;
        Ok(ToolResponse::success(format!(
            "Inserted after line {line}; affected lines {first}-{last}.{}",
            self.snippet(&updated, first, last)
        ))
        .with_diff(diff))
    }

    /// Numbered lines around an edit, so the model can check it without another view.
    fn snippet(&self, content: &str, first: usize, last: usize) -> String {
        let lines: Vec<_> = content.lines().collect();
        let start = first.saturating_sub(SNIPPET_CONTEXT).max(1);
        let end = (last + SNIPPET_CONTEXT).min(lines.len());
        let mut output = format!(" Lines {start}-{end} now read:\n");
        for (index, line) in lines.iter().enumerate().take(end).skip(start - 1) {
            let row = format!("{}: {line}\n", index + 1);
            if output.len() + row.len() > self.max_output_bytes {
                output.push_str("[snippet truncated]\n");
                break;
            }
            output.push_str(&row);
        }
        output
    }

    fn run(
        &self,
        command: EditorCommand,
        escalated: bool,
    ) -> std::result::Result<ToolResponse, ToolError> {
        let path_targets_outside = |command: &EditorCommand| -> bool {
            let p = match command {
                EditorCommand::View { path, .. }
                | EditorCommand::Create { path, .. }
                | EditorCommand::StrReplace { path, .. }
                | EditorCommand::Insert { path, .. } => path.as_path(),
            };
            path_targets_outside_workspace(&self.workspace, p)
        };
        if !escalated {
            if let Some(approval) = self.git_write_approval(&command) {
                return Err(approval);
            }
            if *self.sandbox_mode.read().unwrap() == SandboxMode::ReadOnly {
                if let Some(approval) = self.read_only_write_approval(&command)? {
                    return Err(approval);
                }
            }
        }
        let result = match &command {
            EditorCommand::View { path, view_range } => self.view(path, *view_range, escalated),
            EditorCommand::Create { path, file_text } => self.create(path, file_text, escalated),
            EditorCommand::StrReplace {
                path,
                old_str,
                new_str,
            } => self.str_replace(path, old_str, new_str, escalated),
            EditorCommand::Insert {
                path,
                insert_line,
                new_str,
                expected_before,
                expected_after,
            } => self.insert(
                path,
                *insert_line,
                new_str,
                expected_before.as_deref(),
                expected_after.as_deref(),
                escalated,
            ),
        };
        match result {
            Ok(response) => Ok(response),
            Err(error)
                if !escalated
                    && (is_outside_workspace_error(&error) || path_targets_outside(&command)) =>
            {
                if let Some(approval) = self.outside_workspace_approval(&command) {
                    return Err(approval);
                }
                Err(ToolError::Recoverable(format!("{error:#}")))
            }
            Err(error) => Err(ToolError::Recoverable(format!("{error:#}"))),
        }
    }

    fn git_write_approval(&self, command: &EditorCommand) -> Option<ToolError> {
        match command {
            EditorCommand::View { .. } => None,
            EditorCommand::Create { path, file_text } => {
                if file_text.contains('\0') {
                    return None;
                }
                let resolved = self.workspace.resolve_new_file(path).ok()?;
                if !is_inside_git_dir(&self.workspace, &resolved) {
                    return None;
                }
                let preview = unified_diff(&resolved, "", file_text);
                Some(ToolError::ApprovalRequired {
                    message: format!("create inside .git declined for {}", resolved.display()),
                    summary: format!("create {}", resolved.display()),
                    detail: Some(preview),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                })
            }
            EditorCommand::StrReplace {
                path,
                old_str,
                new_str,
            } => {
                let resolved = self.workspace.resolve_existing(path).ok()?;
                if !is_inside_git_dir(&self.workspace, &resolved) {
                    return None;
                }
                let (resolved, _, _, _, diff) =
                    self.plan_str_replace(path, old_str, new_str, false).ok()?;
                Some(ToolError::ApprovalRequired {
                    message: format!("edit inside .git declined for {}", resolved.display()),
                    summary: format!("str_replace {}", resolved.display()),
                    detail: Some(diff),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                })
            }
            EditorCommand::Insert {
                path,
                insert_line,
                new_str,
                expected_before,
                expected_after,
            } => {
                let resolved = self.workspace.resolve_existing(path).ok()?;
                if !is_inside_git_dir(&self.workspace, &resolved) {
                    return None;
                }
                let (resolved, _, _, _, diff) = self
                    .plan_insert(
                        path,
                        *insert_line,
                        new_str,
                        expected_before.as_deref(),
                        expected_after.as_deref(),
                        false,
                    )
                    .ok()?;
                Some(ToolError::ApprovalRequired {
                    message: format!("insert inside .git declined for {}", resolved.display()),
                    summary: format!("insert {}", resolved.display()),
                    detail: Some(diff),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                })
            }
        }
    }

    fn read_only_write_approval(
        &self,
        command: &EditorCommand,
    ) -> std::result::Result<Option<ToolError>, ToolError> {
        let approval = match command {
            EditorCommand::View { .. } => return Ok(None),
            EditorCommand::Create { path, file_text } => {
                if file_text.contains('\0') {
                    return Err(ToolError::Recoverable(
                        "file_text must be UTF-8 text without NUL bytes".into(),
                    ));
                }
                let resolved = match self.workspace.resolve_new_file(path) {
                    Ok(resolved) => resolved,
                    Err(error)
                        if is_outside_workspace_error(&error)
                            || path_targets_outside_workspace(&self.workspace, path) =>
                    {
                        return Ok(None)
                    }
                    Err(error) => return Err(ToolError::Recoverable(format!("{error:#}"))),
                };
                let preview = unified_diff(&resolved, "", file_text);
                ToolError::ApprovalRequired {
                    message: format!(
                        "write in read-only sandbox declined for {}",
                        resolved.display()
                    ),
                    summary: format!("create {}", resolved.display()),
                    detail: Some(preview),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                }
            }
            EditorCommand::StrReplace {
                path,
                old_str,
                new_str,
            } => {
                let (resolved, _, _, _, diff) =
                    match self.plan_str_replace(path, old_str, new_str, false) {
                        Ok(planned) => planned,
                        Err(error)
                            if is_outside_workspace_error(&error)
                                || path_targets_outside_workspace(&self.workspace, path) =>
                        {
                            return Ok(None)
                        }
                        Err(error) => return Err(ToolError::Recoverable(format!("{error:#}"))),
                    };
                ToolError::ApprovalRequired {
                    message: format!(
                        "write in read-only sandbox declined for {}",
                        resolved.display()
                    ),
                    summary: format!("str_replace {}", resolved.display()),
                    detail: Some(diff),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                }
            }
            EditorCommand::Insert {
                path,
                insert_line,
                new_str,
                expected_before,
                expected_after,
            } => {
                let (resolved, _, _, _, diff) = match self.plan_insert(
                    path,
                    *insert_line,
                    new_str,
                    expected_before.as_deref(),
                    expected_after.as_deref(),
                    false,
                ) {
                    Ok(planned) => planned,
                    Err(error)
                        if is_outside_workspace_error(&error)
                            || path_targets_outside_workspace(&self.workspace, path) =>
                    {
                        return Ok(None)
                    }
                    Err(error) => return Err(ToolError::Recoverable(format!("{error:#}"))),
                };
                ToolError::ApprovalRequired {
                    message: format!(
                        "write in read-only sandbox declined for {}",
                        resolved.display()
                    ),
                    summary: format!("insert {}", resolved.display()),
                    detail: Some(diff),
                    session_pattern: format!("editor-write:{}", resolved.display()),
                }
            }
        };
        Ok(Some(approval))
    }

    fn outside_workspace_approval(&self, command: &EditorCommand) -> Option<ToolError> {
        const DECLINED: &str = "access outside workspace declined";
        match command {
            EditorCommand::View { path, .. } => {
                if path.as_os_str().is_empty() {
                    return None;
                }
                let target = self
                    .workspace
                    .resolve_existing_unconfined(path)
                    .unwrap_or_else(|_| raw_outside_target(&self.workspace, path));
                Some(ToolError::ApprovalRequired {
                    message: DECLINED.to_owned(),
                    summary: format!("view {}", target.display()),
                    detail: None,
                    session_pattern: format!("editor-read:{}", target.display()),
                })
            }
            EditorCommand::Create { path, file_text } => {
                if path.as_os_str().is_empty() {
                    return None;
                }
                let (target, detail) = if file_text.contains('\0') {
                    (raw_outside_target(&self.workspace, path), None)
                } else if let Ok(resolved) = self.workspace.resolve_new_file_unconfined(path) {
                    let preview = unified_diff(&resolved, "", file_text);
                    (resolved, Some(preview))
                } else {
                    (raw_outside_target(&self.workspace, path), None)
                };
                Some(ToolError::ApprovalRequired {
                    message: DECLINED.to_owned(),
                    summary: format!("create {}", target.display()),
                    detail,
                    session_pattern: format!("editor-write:{}", target.display()),
                })
            }
            EditorCommand::StrReplace {
                path,
                old_str,
                new_str,
            } => {
                if path.as_os_str().is_empty() {
                    return None;
                }
                let (target, detail) = match self.plan_str_replace(path, old_str, new_str, true) {
                    Ok((resolved, _, _, _, diff)) => (resolved, Some(diff)),
                    Err(_) => (
                        self.workspace
                            .resolve_existing_unconfined(path)
                            .unwrap_or_else(|_| raw_outside_target(&self.workspace, path)),
                        None,
                    ),
                };
                Some(ToolError::ApprovalRequired {
                    message: DECLINED.to_owned(),
                    summary: format!("str_replace {}", target.display()),
                    detail,
                    session_pattern: format!("editor-write:{}", target.display()),
                })
            }
            EditorCommand::Insert {
                path,
                insert_line,
                new_str,
                expected_before,
                expected_after,
            } => {
                if path.as_os_str().is_empty() {
                    return None;
                }
                let (target, detail) = match self.plan_insert(
                    path,
                    *insert_line,
                    new_str,
                    expected_before.as_deref(),
                    expected_after.as_deref(),
                    true,
                ) {
                    Ok((resolved, _, _, _, diff)) => (resolved, Some(diff)),
                    Err(_) => (
                        self.workspace
                            .resolve_existing_unconfined(path)
                            .unwrap_or_else(|_| raw_outside_target(&self.workspace, path)),
                        None,
                    ),
                };
                Some(ToolError::ApprovalRequired {
                    message: DECLINED.to_owned(),
                    summary: format!("insert {}", target.display()),
                    detail,
                    session_pattern: format!("editor-write:{}", target.display()),
                })
            }
        }
    }
}

fn raw_outside_target(workspace: &Workspace, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.root().join(path)
    }
}

fn is_inside_git_dir(workspace: &Workspace, resolved: &Path) -> bool {
    if let Some(rel) = crate::workspace::relative_to_root(workspace.root(), resolved) {
        if rel.components().any(|component| {
            matches!(
                component,
                std::path::Component::Normal(name)
                    if name.to_str().is_some_and(|text| text.eq_ignore_ascii_case(".git"))
            )
        }) {
            return true;
        }
    }
    worktree_gitdir_within_workspace(workspace.root())
        .is_some_and(|gitdir| crate::workspace::path_within_root(&gitdir, resolved))
}

fn worktree_gitdir_within_workspace(workspace: &Path) -> Option<PathBuf> {
    let dot_git = workspace.join(".git");
    if !dot_git.is_file() {
        return None;
    }
    let contents = fs::read_to_string(&dot_git).ok()?;
    let raw = contents
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))?
        .trim();
    if raw.is_empty() {
        return None;
    }
    let target = Path::new(raw);
    let candidate = if target.is_absolute() {
        target.to_path_buf()
    } else {
        workspace.join(target)
    };
    let canonical = crate::workspace::canonical_simplified(&candidate).ok()?;
    crate::workspace::path_within_root(workspace, &canonical).then_some(canonical)
}

fn is_outside_workspace_error(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}");
    text.contains("path escapes workspace root")
        || text.contains("invalid workspace path: traversal or empty path")
        || text.contains("invalid workspace path: rooted or drive-relative path")
}

fn path_targets_outside_workspace(workspace: &Workspace, path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    if path.components().any(|part| {
        matches!(
            part,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        )
    }) && !path.is_absolute()
    {
        return true;
    }
    if !path.is_absolute() {
        return false;
    }
    let mut probe = path;
    loop {
        if probe.exists() {
            return workspace.resolve_existing(probe).is_err();
        }
        let Some(parent) = probe.parent() else {
            return !path.starts_with(workspace.root());
        };
        probe = parent;
    }
}

fn unified_diff(path: &Path, old: &str, new: &str) -> String {
    let label = path.display().to_string();
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(SNIPPET_CONTEXT)
        .header(&format!("a/{label}"), &format!("b/{label}"))
        .to_string()
}

fn clip(text: &str, limit: usize) -> &str {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn line_text(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line)
}

/// Counts overlapping literal matches and returns the first offset.
fn find_matches(content: &str, needle: &str) -> (usize, Option<usize>) {
    let mut first = None;
    let mut count = 0;
    let mut from = 0;
    while let Some(offset) = content[from..].find(needle) {
        let at = from + offset;
        first.get_or_insert(at);
        count += 1;
        // Step one character, not the whole needle, so overlapping matches count too.
        from = at + content[at..].chars().next().map_or(1, char::len_utf8);
    }
    (count, first)
}

fn line_ending(content: &str) -> &'static str {
    if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

fn normalize_newlines(text: &str, content: &str) -> String {
    let text = text.replace("\r\n", "\n");
    if line_ending(content) == "\r\n" {
        text.replace('\n', "\r\n")
    } else {
        text
    }
}

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
enum EditorCommand {
    View {
        path: PathBuf,
        view_range: Option<[i64; 2]>,
    },
    Create {
        path: PathBuf,
        file_text: String,
    },
    StrReplace {
        path: PathBuf,
        old_str: String,
        new_str: String,
    },
    Insert {
        path: PathBuf,
        insert_line: usize,
        new_str: String,
        expected_before: Option<String>,
        expected_after: Option<String>,
    },
}

#[async_trait]
impl Tool for Editor {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "str_replace_editor",
            "View and edit UTF-8 files inside the workspace. view shows numbered lines; create never overwrites; str_replace needs exactly one literal match of old_str; insert adds new_str after insert_line and checks expected_before/expected_after against the neighboring lines. Edits return the changed lines.",
            json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert"]},
                    "path": {"type": "string", "description": "File path, relative to the workspace root"},
                    "view_range": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "view: [start, end] line numbers from 1; end -1 reads to the end"},
                    "file_text": {"type": "string", "description": "create: the full file contents"},
                    "old_str": {"type": "string", "description": "str_replace: exact text to replace"},
                    "new_str": {"type": "string", "description": "str_replace: replacement text; insert: text to insert"},
                    "insert_line": {"type": "integer", "minimum": 0, "description": "insert: insert after this line; 0 inserts before the first line"},
                    "expected_before": {"type": "string", "description": "insert: exact text of line insert_line; omit when insert_line is 0"},
                    "expected_after": {"type": "string", "description": "insert: exact text of the line after insert_line; omit at the end of the file"}
                },
                "required": ["command", "path"]
            }),
        )
    }

    async fn execute(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolResponse, ToolError> {
        if context.cancellation.is_cancelled() {
            return Err(ToolError::Recoverable("editor cancelled".into()));
        }
        let command: EditorCommand = serde_json::from_value(arguments).map_err(|error| {
            ToolError::Recoverable(format!("invalid editor arguments: {error}"))
        })?;
        let editor = self.clone();
        let escalated = context.escalated;
        tokio::task::spawn_blocking(move || editor.run(command, escalated))
            .await
            .map_err(|error| ToolError::Fatal(anyhow::Error::new(error).context("editor failed")))?
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::test_support::TempWorkspace;

    fn context() -> ToolContext {
        let (output, _) = mpsc::channel(1);
        ToolContext::new(CancellationToken::new(), output)
    }

    #[tokio::test]
    async fn views_numbered_lines_and_creates_without_overwriting() {
        let temp = TempWorkspace::new();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let created = editor
            .execute(
                json!({"command":"create","path":"notes.txt","file_text":"first\nsecond\n"}),
                context(),
            )
            .await;
        assert!(matches!(created, Ok(response) if !response.is_error));
        let viewed = editor
            .execute(
                json!({"command":"view","path":"notes.txt","view_range":[2,-1]}),
                context(),
            )
            .await;
        assert!(matches!(viewed, Ok(response) if response.content == "2: second\n"));
        assert!(matches!(
            editor
                .execute(
                    json!({"command":"create","path":"notes.txt","file_text":"overwritten"}),
                    context()
                )
                .await,
            Err(ToolError::Recoverable(_))
        ));
        assert_eq!(
            fs::read_to_string(temp.0.join("notes.txt")).unwrap(),
            "first\nsecond\n"
        );
        assert!(matches!(
            editor
                .execute(json!({"command":"view","path":"../outside.txt"}), context())
                .await,
            Err(ToolError::ApprovalRequired {
                ref message,
                detail: None,
                ..
            }) if message == "access outside workspace declined"
        ));
    }

    #[tokio::test]
    async fn replaces_one_literal_match_and_preserves_line_endings() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("file.txt"), "alpha\r\nbeta\r\n").unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let replaced = editor.execute(json!({"command":"str_replace","path":"file.txt","old_str":"beta","new_str":"new\nline"}), context()).await;
        assert!(matches!(replaced, Ok(response) if response.content.contains("line 2")));
        let contents = fs::read_to_string(temp.0.join("file.txt")).unwrap();
        assert_eq!(contents, "alpha\r\nnew\r\nline\r\n");
        let ambiguous = editor
            .execute(
                json!({"command":"str_replace","path":"file.txt","old_str":"\r\n","new_str":"x"}),
                context(),
            )
            .await;
        assert!(
            matches!(ambiguous, Err(ToolError::Recoverable(message)) if message.contains("found 3"))
        );
        assert_eq!(
            fs::read_to_string(temp.0.join("file.txt")).unwrap(),
            contents
        );
    }

    #[tokio::test]
    async fn replacing_a_hard_link_does_not_write_outside_the_workspace() {
        let temp = TempWorkspace::new();
        let outside = TempWorkspace::new();
        let outside_path = outside.0.join("outside.txt");
        fs::write(&outside_path, "before\n").unwrap();
        let inside_path = temp.0.join("linked.txt");
        fs::hard_link(&outside_path, &inside_path).unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);

        let result = editor
            .execute(
                json!({"command":"str_replace","path":"linked.txt","old_str":"before","new_str":"after"}),
                context(),
            )
            .await;

        assert!(matches!(result, Ok(response) if !response.is_error));
        assert_eq!(fs::read_to_string(&inside_path).unwrap(), "after\n");
        assert_eq!(fs::read_to_string(&outside_path).unwrap(), "before\n");

        let inserted_path = temp.0.join("inserted.txt");
        fs::hard_link(&outside_path, &inserted_path).unwrap();
        let inserted = editor
            .execute(
                json!({"command":"insert","path":"inserted.txt","insert_line":1,"new_str":"next\n","expected_before":"before"}),
                context(),
            )
            .await;
        assert!(matches!(inserted, Ok(response) if !response.is_error));
        assert_eq!(
            fs::read_to_string(&inserted_path).unwrap(),
            "before\nnext\n"
        );
        assert_eq!(fs::read_to_string(&outside_path).unwrap(), "before\n");
    }

    #[test]
    fn failed_replacement_removes_staged_file() {
        let temp = TempWorkspace::new();
        let target = temp.0.join("occupied");
        fs::create_dir(&target).unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);

        let result = editor.write_replacement(&target, "new text");

        assert!(result.is_err());
        assert!(target.is_dir());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);

        // Read-only target permissions copied onto the staging file must be cleared before cleanup.
        let readonly_file = temp.0.join("readonly_dir");
        fs::create_dir(&readonly_file).unwrap();
        let mut perms = fs::metadata(&readonly_file).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&readonly_file, perms).unwrap();
        let ro_res = editor.write_replacement(&readonly_file, "new text");
        let mut restore = fs::metadata(&readonly_file).unwrap().permissions();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            restore.set_mode(restore.mode() | 0o200);
        }
        #[cfg(not(unix))]
        restore.set_readonly(false);
        fs::set_permissions(&readonly_file, restore).unwrap();
        assert!(ro_res.is_err());
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 2);
    }

    #[tokio::test]
    async fn inserts_only_with_matching_neighboring_context() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("file.txt"), "one\r\ntwo").unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let inserted = editor.execute(json!({"command":"insert","path":"file.txt","insert_line":1,"new_str":"middle","expected_before":"one","expected_after":"two"}), context()).await;
        assert!(matches!(inserted, Ok(response) if response.content.contains("2-2")));
        let contents = fs::read_to_string(temp.0.join("file.txt")).unwrap();
        assert_eq!(contents, "one\r\nmiddle\r\ntwo");
        let stale = editor.execute(json!({"command":"insert","path":"file.txt","insert_line":1,"new_str":"bad","expected_before":"one","expected_after":"two"}), context()).await;
        assert!(
            matches!(&stale, Err(ToolError::Recoverable(message)) if message.contains(r#"use expected_before = "one" and expected_after = "middle""#))
        );
        assert_eq!(
            fs::read_to_string(temp.0.join("file.txt")).unwrap(),
            contents
        );
        let prepend = editor.execute(json!({"command":"insert","path":"file.txt","insert_line":0,"new_str":"top","expected_after":"one"}), context()).await;
        assert!(prepend.is_ok());
        assert!(fs::read_to_string(temp.0.join("file.txt"))
            .unwrap()
            .starts_with("top\r\none"));
    }

    #[tokio::test]
    async fn bounds_views_and_rejects_binary_or_invalid_utf8() {
        let temp = TempWorkspace::new();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 24);
        fs::write(
            temp.0.join("long.txt"),
            "a very long first line\na second line\n",
        )
        .unwrap();
        let view = |range: Value| {
            let editor = editor.clone();
            async move {
                editor
                    .execute(
                        json!({"command":"view","path":"long.txt","view_range":range}),
                        context(),
                    )
                    .await
            }
        };
        let clipped = view(Value::Null).await.map(|response| response.content);
        assert!(
            matches!(&clipped, Ok(content) if content == "1: a very long first lin [line clipped]\n[showing lines 1-1 of 2; continue with view_range [2, 2]]\n"),
            "{clipped:?}"
        );
        let rest = view(json!([2, -1])).await.map(|response| response.content);
        assert!(matches!(&rest, Ok(content) if content == "2: a second line\n"));
        let wide = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);
        let clamped = wide
            .execute(
                json!({"command":"view","path":"long.txt","view_range":[1, 99]}),
                context(),
            )
            .await;
        assert!(
            matches!(clamped, Ok(response) if response.content == "1: a very long first line\n2: a second line\n")
        );
        assert!(
            matches!(view(json!([9, -1])).await, Err(ToolError::Recoverable(message)) if message.contains("after the last line"))
        );
        assert!(
            matches!(view(json!([2, 1])).await, Err(ToolError::Recoverable(message)) if message.contains("at least the start"))
        );

        fs::write(temp.0.join("binary"), [b'a', 0]).unwrap();
        assert!(
            matches!(editor.execute(json!({"command":"view","path":"binary"}), context()).await, Err(ToolError::Recoverable(message)) if message.contains("binary"))
        );
        fs::write(temp.0.join("invalid"), [0xff]).unwrap();
        assert!(
            matches!(editor.execute(json!({"command":"view","path":"invalid"}), context()).await, Err(ToolError::Recoverable(message)) if message.contains("UTF-8"))
        );
        fs::create_dir(temp.0.join("folder")).unwrap();
        assert!(
            matches!(editor.execute(json!({"command":"view","path":"folder"}), context()).await, Err(ToolError::Recoverable(message)) if message.contains("is a directory"))
        );
        fs::File::create(temp.0.join("huge.log"))
            .unwrap()
            .set_len(MAX_FILE_BYTES + 1)
            .unwrap();
        assert!(
            matches!(editor.execute(json!({"command":"view","path":"huge.log"}), context()).await, Err(ToolError::Recoverable(message)) if message.contains("too large"))
        );
    }

    #[tokio::test]
    async fn edits_return_the_changed_lines_with_context() {
        let temp = TempWorkspace::new();
        let text: String = (1..=10).map(|number| format!("line {number}\n")).collect();
        fs::write(temp.0.join("file.txt"), text).unwrap();
        fs::write(temp.0.join("short.txt"), "a\nb\n").unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);
        let replaced = editor
            .execute(
                json!({"command":"str_replace","path":"file.txt","old_str":"line 5\n","new_str":"five\nfive and a half\n"}),
                context(),
            )
            .await
            .map(|response| response.content);
        assert!(
            matches!(&replaced, Ok(content) if content.starts_with("Replaced 1 match at line 5. Lines 2-10 now read:\n2: line 2\n")
                && content.contains("5: five\n6: five and a half\n7: line 6\n")),
            "{replaced:?}"
        );
        let inserted = editor
            .execute(
                json!({"command":"insert","path":"short.txt","insert_line":1,"new_str":"x","expected_before":"a","expected_after":"b"}),
                context(),
            )
            .await
            .map(|response| response.content);
        assert!(
            matches!(&inserted, Ok(content) if content == "Inserted after line 1; affected lines 2-2. Lines 1-3 now read:\n1: a\n2: x\n3: b\n"),
            "{inserted:?}"
        );
    }

    #[tokio::test]
    async fn matches_multiline_old_str_in_crlf_files() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("file.txt"), "alpha\r\nbeta\r\ngamma\r\n").unwrap();
        fs::write(temp.0.join("mixed.txt"), "a\r\nb\nc\n").unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let replaced = editor
            .execute(
                json!({"command":"str_replace","path":"file.txt","old_str":"alpha\nbeta","new_str":"one\ntwo"}),
                context(),
            )
            .await;
        assert!(matches!(replaced, Ok(response) if response.content.contains("line 1")));
        assert_eq!(
            fs::read_to_string(temp.0.join("file.txt")).unwrap(),
            "one\r\ntwo\r\ngamma\r\n"
        );
        let mixed = editor
            .execute(
                json!({"command":"str_replace","path":"mixed.txt","old_str":"b\nc","new_str":"x"}),
                context(),
            )
            .await;
        assert!(matches!(mixed, Ok(response) if response.content.contains("line 2")));
        assert_eq!(
            fs::read_to_string(temp.0.join("mixed.txt")).unwrap(),
            "a\r\nx\n"
        );
    }

    #[tokio::test]
    async fn errors_include_their_underlying_cause() {
        let temp = TempWorkspace::new();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let missing = editor
            .execute(json!({"command":"view","path":"missing.txt"}), context())
            .await;
        assert!(
            matches!(&missing, Err(ToolError::Recoverable(message)) if message.starts_with("file does not exist: ") && message.len() > "file does not exist: ".len())
        );
    }

    #[tokio::test]
    async fn overlapping_replacements_are_ambiguous() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("file.txt"), "ababa").unwrap();
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 64);
        let result = editor
            .execute(
                json!({"command":"str_replace","path":"file.txt","old_str":"aba","new_str":"X"}),
                context(),
            )
            .await;
        assert!(
            matches!(result, Err(ToolError::Recoverable(message)) if message.contains("found 2"))
        );
        assert_eq!(
            fs::read_to_string(temp.0.join("file.txt")).unwrap(),
            "ababa"
        );
    }

    #[tokio::test]
    async fn generates_unified_diff_and_requests_approval_outside_workspace() {
        let workspace_dir = TempWorkspace::new();
        let outside_dir = TempWorkspace::new();
        fs::write(workspace_dir.0.join("inside.txt"), "one\ntwo\nthree\n").unwrap();
        let outside_file = outside_dir.0.join("outside.txt");
        fs::write(&outside_file, "alpha\nbeta\n").unwrap();

        let editor = Editor::new(Workspace::new(&workspace_dir.0).unwrap(), 1024);
        let inside_edit = editor
            .execute(
                json!({"command":"str_replace","path":"inside.txt","old_str":"two","new_str":"TWO"}),
                context(),
            )
            .await
            .unwrap();
        let diff = inside_edit.diff.expect("unified diff attached");
        assert!(diff.contains("-two") && diff.contains("+TWO"), "{diff}");

        let denied = editor
            .execute(
                json!({"command":"str_replace","path":outside_file,"old_str":"beta","new_str":"BETA"}),
                context(),
            )
            .await;
        match denied {
            Err(ToolError::ApprovalRequired {
                detail: Some(diff), ..
            }) => {
                assert!(diff.contains("-beta") && diff.contains("+BETA"), "{diff}");
            }
            other => panic!("expected ApprovalRequired with diff, got {other:?}"),
        }

        let (output, _) = mpsc::channel(1);
        let mut escalated_ctx = ToolContext::new(CancellationToken::new(), output);
        escalated_ctx.escalated = true;
        let allowed = editor
            .execute(
                json!({"command":"str_replace","path":outside_file,"old_str":"beta","new_str":"BETA"}),
                escalated_ctx,
            )
            .await
            .unwrap();
        assert!(!allowed.is_error);
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "alpha\nBETA\n");
    }

    #[tokio::test]
    async fn requires_approval_to_write_inside_dot_git_while_allowing_views() {
        let temp = TempWorkspace::new();
        fs::create_dir_all(temp.0.join(".git/hooks")).unwrap();
        fs::write(temp.0.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
        fs::write(temp.0.join(".gitignore"), "target/\n").unwrap();

        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);

        // Reading .git/config and editing .gitignore work without approval.
        let viewed = editor
            .execute(json!({"command":"view","path":".git/config"}), context())
            .await
            .unwrap();
        assert!(viewed.content.contains("[core]"));

        let gitignore = editor
            .execute(
                json!({"command":"str_replace","path":".gitignore","old_str":"target/","new_str":"target/\ndist/"}),
                context(),
            )
            .await
            .unwrap();
        assert!(!gitignore.is_error);

        // Mutating .git/config or creating .git/hooks/pre-commit requires approval.
        let edit_git = editor
            .execute(
                json!({"command":"str_replace","path":".git/config","old_str":"bare = false","new_str":"bare = true"}),
                context(),
            )
            .await;
        assert!(matches!(
            edit_git,
            Err(ToolError::ApprovalRequired {
                detail: Some(_),
                ..
            })
        ));

        let create_hook = editor
            .execute(
                json!({"command":"create","path":".git/hooks/pre-commit","file_text":"#!/bin/sh\nexit 0\n"}),
                context(),
            )
            .await;
        assert!(matches!(
            create_hook,
            Err(ToolError::ApprovalRequired { .. })
        ));

        // Escalated execution succeeds.
        let (output, _) = mpsc::channel(1);
        let mut esc = ToolContext::new(CancellationToken::new(), output);
        esc.escalated = true;
        let ok = editor
            .execute(
                json!({"command":"str_replace","path":".git/config","old_str":"bare = false","new_str":"bare = true"}),
                esc,
            )
            .await
            .unwrap();
        assert!(!ok.is_error);
    }

    #[tokio::test]
    async fn read_only_sandbox_requires_approval_for_writes_and_allows_views() {
        let temp = TempWorkspace::new();
        let file_path = temp.0.join("notes.txt");
        fs::write(&file_path, "one\ntwo\n").unwrap();

        let sandbox_mode = Arc::new(RwLock::new(SandboxMode::ReadOnly));
        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024)
            .with_sandbox_mode(Arc::clone(&sandbox_mode));

        let viewed = editor
            .execute(json!({"command":"view","path":"notes.txt"}), context())
            .await
            .unwrap();
        assert!(viewed.content.contains("1: one"));

        let created = editor
            .execute(
                json!({"command":"create","path":"new.txt","file_text":"hello\n"}),
                context(),
            )
            .await;
        assert!(matches!(
            created,
            Err(ToolError::ApprovalRequired {
                detail: Some(ref diff),
                ref session_pattern,
                ..
            }) if diff.contains("+hello") && session_pattern.starts_with("editor-write:")
        ));
        assert!(!temp.0.join("new.txt").exists());

        let replaced = editor
            .execute(
                json!({"command":"str_replace","path":"notes.txt","old_str":"two","new_str":"TWO"}),
                context(),
            )
            .await;
        assert!(matches!(
            replaced,
            Err(ToolError::ApprovalRequired {
                detail: Some(ref diff),
                ref session_pattern,
                ..
            }) if diff.contains("+TWO") && session_pattern.starts_with("editor-write:")
        ));
        assert_eq!(fs::read_to_string(&file_path).unwrap(), "one\ntwo\n");

        let inserted = editor
            .execute(
                json!({"command":"insert","path":"notes.txt","insert_line":1,"new_str":"mid","expected_before":"one","expected_after":"two"}),
                context(),
            )
            .await;
        assert!(matches!(
            inserted,
            Err(ToolError::ApprovalRequired {
                detail: Some(ref diff),
                ref session_pattern,
                ..
            }) if diff.contains("+mid") && session_pattern.starts_with("editor-write:")
        ));
        assert_eq!(fs::read_to_string(&file_path).unwrap(), "one\ntwo\n");

        // Escalated write succeeds in read-only mode.
        let (output, _) = mpsc::channel(1);
        let mut esc = ToolContext::new(CancellationToken::new(), output);
        esc.escalated = true;
        let ok = editor
            .execute(
                json!({"command":"str_replace","path":"notes.txt","old_str":"two","new_str":"TWO"}),
                esc,
            )
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(fs::read_to_string(&file_path).unwrap(), "one\nTWO\n");

        // Dynamically switching the shared mode toggles enforcement.
        *sandbox_mode.write().unwrap() = SandboxMode::WorkspaceWrite;
        let created_ok = editor
            .execute(
                json!({"command":"create","path":"new.txt","file_text":"hello\n"}),
                context(),
            )
            .await
            .unwrap();
        assert!(!created_ok.is_error);
        assert_eq!(
            fs::read_to_string(temp.0.join("new.txt")).unwrap(),
            "hello\n"
        );

        *sandbox_mode.write().unwrap() = SandboxMode::ReadOnly;
        let blocked_again = editor
            .execute(
                json!({"command":"str_replace","path":"new.txt","old_str":"hello","new_str":"hi"}),
                context(),
            )
            .await;
        assert!(matches!(
            blocked_again,
            Err(ToolError::ApprovalRequired { .. })
        ));
    }

    #[tokio::test]
    async fn outside_workspace_patterns_split_reads_from_writes_and_hide_oracle() {
        let workspace_dir = TempWorkspace::new();
        let outside_dir = TempWorkspace::new();
        let outside_existing = outside_dir.0.join("secret.txt");
        fs::write(&outside_existing, "secret-token\n").unwrap();
        let outside_missing = outside_dir.0.join("missing.txt");
        let editor = Editor::new(Workspace::new(&workspace_dir.0).unwrap(), 1024);

        let view_existing = editor
            .execute(
                json!({"command":"view","path":&outside_existing}),
                context(),
            )
            .await;
        let view_missing = editor
            .execute(json!({"command":"view","path":&outside_missing}), context())
            .await;
        match (&view_existing, &view_missing) {
            (
                Err(ToolError::ApprovalRequired {
                    message: m1,
                    detail: None,
                    session_pattern: p1,
                    ..
                }),
                Err(ToolError::ApprovalRequired {
                    message: m2,
                    detail: None,
                    session_pattern: p2,
                    ..
                }),
            ) => {
                assert_eq!(m1, "access outside workspace declined");
                assert_eq!(m1, m2);
                assert!(p1.starts_with("editor-read:"));
                assert!(p2.starts_with("editor-read:"));
            }
            other => panic!("expected opaque ApprovalRequired for both views, got {other:?}"),
        }

        let edit_miss = editor
            .execute(
                json!({"command":"str_replace","path":&outside_existing,"old_str":"wrong","new_str":"x"}),
                context(),
            )
            .await;
        let edit_nonexistent = editor
            .execute(
                json!({"command":"str_replace","path":&outside_missing,"old_str":"wrong","new_str":"x"}),
                context(),
            )
            .await;
        match (&edit_miss, &edit_nonexistent) {
            (
                Err(ToolError::ApprovalRequired {
                    message: m1,
                    detail: None,
                    session_pattern: p1,
                    ..
                }),
                Err(ToolError::ApprovalRequired {
                    message: m2,
                    detail: None,
                    session_pattern: p2,
                    ..
                }),
            ) => {
                assert_eq!(m1, "access outside workspace declined");
                assert_eq!(m1, m2);
                assert!(p1.starts_with("editor-write:"));
                assert!(p2.starts_with("editor-write:"));
            }
            other => {
                panic!("expected opaque ApprovalRequired for failed outside edits, got {other:?}")
            }
        }
    }

    #[tokio::test]
    async fn protects_nested_case_insensitive_and_worktree_git_dirs() {
        let temp = TempWorkspace::new();
        fs::create_dir_all(temp.0.join("sub/.git/hooks")).unwrap();
        fs::write(temp.0.join("sub/.git/hooks/pre-commit"), "echo 1\n").unwrap();
        fs::create_dir_all(temp.0.join(".GIT")).unwrap();
        fs::write(temp.0.join(".GIT/config"), "bare = false\n").unwrap();

        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);
        for (path, old) in [
            ("sub/.git/hooks/pre-commit", "echo 1"),
            (".GIT/config", "bare = false"),
        ] {
            let res = editor
                .execute(
                    json!({"command":"str_replace","path":path,"old_str":old,"new_str":"x"}),
                    context(),
                )
                .await;
            assert!(
                matches!(
                    res,
                    Err(ToolError::ApprovalRequired {
                        ref session_pattern,
                        ..
                    }) if session_pattern.starts_with("editor-write:")
                ),
                "expected approval for {path}, got {res:?}"
            );
        }

        let worktree = TempWorkspace::new();
        fs::create_dir_all(worktree.0.join("wt-git")).unwrap();
        fs::write(worktree.0.join("wt-git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(worktree.0.join(".git"), "gitdir: wt-git\n").unwrap();

        let wt_editor = Editor::new(Workspace::new(&worktree.0).unwrap(), 1024);
        let res = wt_editor
            .execute(
                json!({"command":"str_replace","path":"wt-git/HEAD","old_str":"main","new_str":"x"}),
                context(),
            )
            .await;
        assert!(
            matches!(
                res,
                Err(ToolError::ApprovalRequired {
                    ref session_pattern,
                    ..
                }) if session_pattern.starts_with("editor-write:")
            ),
            "expected approval for worktree gitdir, got {res:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn str_replace_preserves_private_file_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let temp = TempWorkspace::new();
        let secret = temp.0.join("secret.env");
        fs::write(&secret, "KEY=old\n").unwrap();
        fs::set_permissions(&secret, fs::Permissions::from_mode(0o600)).unwrap();

        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);
        editor
            .execute(
                json!({"command":"str_replace","path":"secret.env","old_str":"old","new_str":"new"}),
                context(),
            )
            .await
            .unwrap();
        let mode = fs::metadata(&secret).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        assert_eq!(fs::read_to_string(&secret).unwrap(), "KEY=new\n");
    }

    #[tokio::test]
    async fn insert_newline_prefixed_text_into_crlf_without_trailing_newline_does_not_duplicate() {
        let temp = TempWorkspace::new();
        let file = temp.0.join("crlf.txt");
        fs::write(&file, "a\r\nb").unwrap();

        let editor = Editor::new(Workspace::new(&temp.0).unwrap(), 1024);
        editor
            .execute(
                json!({
                    "command": "insert",
                    "path": "crlf.txt",
                    "insert_line": 2,
                    "new_str": "\nc",
                    "expected_before": "b"
                }),
                context(),
            )
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "a\r\nb\r\nc");
    }
}
