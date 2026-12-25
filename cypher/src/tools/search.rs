use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{Tool, ToolContext, ToolDefinition, ToolError, ToolResponse};
use crate::workspace::Workspace;

const MAX_GLOB_RESULTS: usize = 200;
const MAX_GREP_MATCHES: usize = 200;
const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;
const ALWAYS_SKIP_DIRS: &[&str] = &[".git", ".hg", ".svn"];
const DEFAULT_SKIP_DIRS: &[&str] = &["target", "node_modules"];

#[derive(Clone)]
pub struct GlobTool {
    workspace: Workspace,
    max_output_bytes: usize,
}

impl GlobTool {
    pub fn new(workspace: Workspace, max_output_bytes: usize) -> Self {
        Self {
            workspace,
            max_output_bytes,
        }
    }
}

#[derive(Deserialize)]
struct GlobArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
}

#[async_trait]
impl Tool for GlobTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "glob",
            "Find files inside the workspace matching a glob pattern (supports *, **, ?).",
            json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern relative to search root, e.g. '**/*.rs' or 'src/*.go'."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional directory inside the workspace to search (defaults to workspace root)."
                    }
                },
                "required": ["pattern"]
            }),
        )
    }

    async fn execute(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolResponse, ToolError> {
        let args: GlobArgs = serde_json::from_value(arguments)
            .map_err(|err| ToolError::Recoverable(format!("invalid glob arguments: {err}")))?;
        let pattern = args.pattern.trim();
        if pattern.is_empty() {
            return Err(ToolError::Recoverable(
                "glob pattern must not be empty".into(),
            ));
        }

        let base = resolve_search_root(&self.workspace, args.path.as_deref())
            .map_err(|err| ToolError::Recoverable(format!("{err:#}")))?;

        let workspace_root = self.workspace.root().to_path_buf();
        let max_bytes = self.max_output_bytes;
        let pattern = pattern.to_owned();
        let cancel = context.cancellation;

        let result = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut files = Vec::new();
            collect_files(&base, &workspace_root, &base, &cancel, &mut files, None)?;
            let mut matches = Vec::new();
            for abs in files {
                if cancel.is_cancelled() {
                    bail!("glob cancelled");
                }
                let rel_base = abs.strip_prefix(&base).unwrap_or(&abs);
                let rel_ws = abs.strip_prefix(&workspace_root).unwrap_or(&abs);
                let rel_base_str = normalize_slashes(rel_base);
                if glob_matches(&pattern, &rel_base_str) {
                    matches.push(normalize_slashes(rel_ws));
                }
            }
            matches.sort();

            if matches.is_empty() {
                return Ok("No matching files.".to_owned());
            }

            let total = matches.len();
            let mut out = String::new();
            let mut shown = 0usize;
            for entry in matches.into_iter().take(MAX_GLOB_RESULTS) {
                let line = format!("{entry}\n");
                if out.len() + line.len() > max_bytes && !out.is_empty() {
                    break;
                }
                out.push_str(&line);
                shown += 1;
            }
            if shown < total {
                out.push_str(&format!("[showing {shown} of {total} matches]\n"));
            }
            Ok(out)
        })
        .await
        .map_err(|err| ToolError::Fatal(anyhow::anyhow!("glob task failed: {err}")))?;

        match result {
            Ok(text) => Ok(ToolResponse::success(text)),
            Err(err) => Err(ToolError::Recoverable(format!("{err:#}"))),
        }
    }
}

#[derive(Clone)]
pub struct GrepTool {
    workspace: Workspace,
    max_output_bytes: usize,
}

impl GrepTool {
    pub fn new(workspace: Workspace, max_output_bytes: usize) -> Self {
        Self {
            workspace,
            max_output_bytes,
        }
    }
}

#[derive(Deserialize)]
struct GrepArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<String>,
    #[serde(default)]
    case_insensitive: bool,
}

#[async_trait]
impl Tool for GrepTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::new(
            "grep",
            "Search UTF-8 text files inside the workspace. Supports literal text, '|' alternation, '^' line start, '$' line end, and '.*'.",
            json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Search query (text, or alternatives joined with '|')."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional file or directory inside the workspace (defaults to workspace root)."
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional file glob filter, e.g. '*.rs' or 'src/**/*.ts'."
                    },
                    "case_insensitive": {
                        "type": "boolean",
                        "description": "Case-insensitive matching (default false)."
                    }
                },
                "required": ["pattern"]
            }),
        )
    }

    async fn execute(
        &self,
        arguments: Value,
        context: ToolContext,
    ) -> Result<ToolResponse, ToolError> {
        let args: GrepArgs = serde_json::from_value(arguments)
            .map_err(|err| ToolError::Recoverable(format!("invalid grep arguments: {err}")))?;
        if args.pattern.is_empty() {
            return Err(ToolError::Recoverable(
                "grep pattern must not be empty".into(),
            ));
        }

        let target = resolve_search_target(&self.workspace, args.path.as_deref())
            .map_err(|err| ToolError::Recoverable(format!("{err:#}")))?;

        let workspace_root = self.workspace.root().to_path_buf();
        let max_bytes = self.max_output_bytes;
        let cancel = context.cancellation;

        let result = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut files = Vec::new();
            if target.is_file() {
                files.push(target.clone());
            } else {
                collect_files(&target, &workspace_root, &target, &cancel, &mut files, None)?;
            }
            files.sort();

            let mut out = String::new();
            let mut match_count = 0usize;
            let mut truncated = false;

            for abs in files {
                if cancel.is_cancelled() {
                    bail!("grep cancelled");
                }
                let rel_ws = abs.strip_prefix(&workspace_root).unwrap_or(&abs);
                let rel_ws_str = normalize_slashes(rel_ws);
                if let Some(glob_pat) = args.glob.as_deref().filter(|g| !g.trim().is_empty()) {
                    let file_name = abs.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    if !glob_matches(glob_pat.trim(), &rel_ws_str)
                        && !glob_matches(glob_pat.trim(), file_name)
                    {
                        continue;
                    }
                }
                let Ok(meta) = fs::metadata(&abs) else {
                    continue;
                };
                if meta.len() > MAX_SEARCH_FILE_BYTES {
                    continue;
                }
                let Ok(bytes) = fs::read(&abs) else {
                    continue;
                };
                if bytes.contains(&0) {
                    continue;
                }
                let Ok(text) = std::str::from_utf8(&bytes) else {
                    continue;
                };

                for (idx, line) in text.lines().enumerate() {
                    if line_matches(&args.pattern, line, args.case_insensitive) {
                        let row = format!("{rel_ws_str}:{}: {line}\n", idx + 1);
                        if match_count >= MAX_GREP_MATCHES
                            || (out.len() + row.len() > max_bytes && !out.is_empty())
                        {
                            truncated = true;
                            break;
                        }
                        if row.len() > max_bytes && out.is_empty() {
                            let mut end = max_bytes.saturating_sub(16);
                            while !row.is_char_boundary(end) {
                                end -= 1;
                            }
                            out.push_str(&row[..end]);
                            out.push_str(" [clipped]\n");
                            match_count += 1;
                            truncated = true;
                            break;
                        }
                        out.push_str(&row);
                        match_count += 1;
                    }
                }
                if truncated {
                    break;
                }
            }

            if match_count == 0 {
                return Ok("No matches found.".to_owned());
            }
            if truncated {
                out.push_str(&format!("[truncated after {match_count} matches]\n"));
            }
            Ok(out)
        })
        .await
        .map_err(|err| ToolError::Fatal(anyhow::anyhow!("grep task failed: {err}")))?;

        match result {
            Ok(text) => Ok(ToolResponse::success(text)),
            Err(err) => Err(ToolError::Recoverable(format!("{err:#}"))),
        }
    }
}

fn resolve_search_root(workspace: &Workspace, path: Option<&str>) -> Result<PathBuf> {
    let target = resolve_search_target(workspace, path)?;
    if !target.is_dir() {
        bail!("{} is not a directory", target.display());
    }
    Ok(target)
}

fn resolve_search_target(workspace: &Workspace, path: Option<&str>) -> Result<PathBuf> {
    match path.map(str::trim).filter(|p| !p.is_empty()) {
        None | Some(".") => Ok(workspace.root().to_path_buf()),
        Some(raw) => workspace
            .resolve_existing(Path::new(raw))
            .with_context(|| format!("invalid workspace path: {raw}")),
    }
}

pub(crate) fn collect_workspace_files(root: &Path, limit: usize) -> Vec<String> {
    let cancel = tokio_util::sync::CancellationToken::new();
    let mut files = Vec::new();
    let _ = collect_files(root, root, root, &cancel, &mut files, Some(limit));
    let mut rels: Vec<String> = files
        .into_iter()
        .filter_map(|abs| abs.strip_prefix(root).ok().map(normalize_slashes))
        .collect();
    rels.sort();
    rels
}

#[derive(Clone, Debug)]
struct IgnoreRule {
    negated: bool,
    dir_only: bool,
    anchored: bool,
    pattern: String,
}

#[derive(Clone, Debug)]
struct IgnoreScope {
    base_rel: String,
    rules: Vec<IgnoreRule>,
}

#[derive(Default)]
struct IgnoreMatcher {
    scopes: Vec<IgnoreScope>,
}

impl IgnoreMatcher {
    fn from_workspace_to_root(workspace_root: &Path, search_root: &Path) -> Self {
        let mut matcher = Self::default();
        if let Some(exclude) = resolve_git_exclude(workspace_root) {
            matcher.push_file(&exclude, "");
        }
        let root_ignore = workspace_root.join(".gitignore");
        if root_ignore.is_file() {
            matcher.push_file(&root_ignore, "");
        }
        if search_root != workspace_root {
            if let Ok(rel) = search_root.strip_prefix(workspace_root) {
                let mut cur = workspace_root.to_path_buf();
                let components: Vec<_> = rel.components().collect();
                // Push scopes strictly between workspace_root and search_root;
                // collect_files_inner handles search_root's own .gitignore.
                for comp in components.iter().take(components.len().saturating_sub(1)) {
                    cur.push(comp);
                    let ignore_path = cur.join(".gitignore");
                    if ignore_path.is_file() {
                        if let Ok(rel_ws) = cur.strip_prefix(workspace_root) {
                            matcher.push_file(&ignore_path, &normalize_slashes(rel_ws));
                        }
                    }
                }
            }
        }
        matcher
    }

    fn push_file(&mut self, path: &Path, base_rel: &str) -> bool {
        let Ok(text) = fs::read_to_string(path) else {
            return false;
        };
        let rules = parse_gitignore(&text);
        if rules.is_empty() {
            return false;
        }
        self.scopes.push(IgnoreScope {
            base_rel: base_rel.to_owned(),
            rules,
        });
        true
    }

    fn pop(&mut self) {
        self.scopes.pop();
    }

    /// Returns `Some(true)` if ignored, `Some(false)` if explicitly un-ignored by `!`,
    /// or `None` if no rule matched.
    fn decision(&self, rel_ws: &str, is_dir: bool) -> Option<bool> {
        let mut result = None;
        for scope in &self.scopes {
            let rel_in_scope = if scope.base_rel.is_empty() {
                Some(rel_ws)
            } else {
                rel_ws
                    .strip_prefix(&scope.base_rel)
                    .and_then(|rest| rest.strip_prefix('/'))
            };
            let Some(rel) = rel_in_scope.filter(|s| !s.is_empty()) else {
                continue;
            };
            let file_name = rel.rsplit('/').next().unwrap_or(rel);
            for rule in &scope.rules {
                if rule.dir_only && !is_dir {
                    continue;
                }
                let matched = if rule.anchored {
                    glob_matches(&rule.pattern, rel)
                } else {
                    wildcard_match(&rule.pattern, file_name)
                };
                if matched {
                    result = Some(!rule.negated);
                }
            }
        }
        result
    }
}

fn resolve_git_exclude(workspace_root: &Path) -> Option<PathBuf> {
    let dot_git = workspace_root.join(".git");
    let git_dir = if dot_git.is_dir() {
        dot_git
    } else if dot_git.is_file() {
        let content = fs::read_to_string(&dot_git).ok()?;
        let raw = content
            .lines()
            .find_map(|line| line.trim().strip_prefix("gitdir:"))?
            .trim();
        let path = Path::new(raw);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            workspace_root.join(path)
        }
    } else {
        return None;
    };
    let exclude = git_dir.join("info").join("exclude");
    exclude.is_file().then_some(exclude)
}

fn parse_gitignore(contents: &str) -> Vec<IgnoreRule> {
    let mut rules = Vec::new();
    for raw_line in contents.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let trimmed = trim_unescaped_trailing_spaces(line);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (negated, rest) = if let Some(after) = trimmed.strip_prefix('!') {
            (true, after)
        } else {
            (false, trimmed)
        };
        let (dir_only, rest) = if let Some(before) = rest.strip_suffix('/') {
            (true, before)
        } else {
            (false, rest)
        };
        if rest.is_empty() {
            continue;
        }
        let anchored = rest.starts_with('/') || rest.contains('/');
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        if rest.is_empty() {
            continue;
        }
        let pattern = unescape_gitignore(rest);
        rules.push(IgnoreRule {
            negated,
            dir_only,
            anchored,
            pattern,
        });
    }
    rules
}

fn trim_unescaped_trailing_spaces(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b' ' {
        let mut backslashes = 0usize;
        let mut idx = end - 1;
        while idx > 0 && bytes[idx - 1] == b'\\' {
            backslashes += 1;
            idx -= 1;
        }
        if backslashes % 2 == 1 {
            break;
        }
        end -= 1;
    }
    &line[..end]
}

fn unescape_gitignore(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn collect_files(
    dir: &Path,
    workspace_root: &Path,
    search_root: &Path,
    cancel: &tokio_util::sync::CancellationToken,
    out: &mut Vec<PathBuf>,
    limit: Option<usize>,
) -> Result<()> {
    let mut matcher = IgnoreMatcher::from_workspace_to_root(workspace_root, search_root);
    collect_files_inner(
        dir,
        workspace_root,
        search_root,
        &mut matcher,
        cancel,
        out,
        limit,
    )
}

fn collect_files_inner(
    dir: &Path,
    workspace_root: &Path,
    search_root: &Path,
    matcher: &mut IgnoreMatcher,
    cancel: &tokio_util::sync::CancellationToken,
    out: &mut Vec<PathBuf>,
    limit: Option<usize>,
) -> Result<()> {
    if cancel.is_cancelled() {
        bail!("search cancelled");
    }
    if limit.is_some_and(|max| out.len() >= max) {
        return Ok(());
    }
    let pushed_local = if dir != workspace_root {
        let local_ignore = dir.join(".gitignore");
        if local_ignore.is_file() {
            if let Ok(rel) = dir.strip_prefix(workspace_root) {
                matcher.push_file(&local_ignore, &normalize_slashes(rel))
            } else {
                false
            }
        } else {
            false
        }
    } else {
        false
    };

    let Ok(entries) = fs::read_dir(dir) else {
        if pushed_local {
            matcher.pop();
        }
        return Ok(());
    };
    for entry in entries.flatten() {
        if limit.is_some_and(|max| out.len() >= max) {
            break;
        }
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let is_dir = file_type.is_dir();
        let is_file = file_type.is_file();
        if !is_dir && !is_file {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if is_dir && path != search_root && ALWAYS_SKIP_DIRS.contains(&name.as_ref()) {
            continue;
        }
        let rel_ws = path
            .strip_prefix(workspace_root)
            .map(normalize_slashes)
            .unwrap_or_else(|_| normalize_slashes(&path));
        let decision = matcher.decision(&rel_ws, is_dir);
        if decision == Some(true) {
            continue;
        }
        if is_dir
            && path != search_root
            && DEFAULT_SKIP_DIRS.contains(&name.as_ref())
            && decision != Some(false)
        {
            continue;
        }
        if is_dir {
            collect_files_inner(
                &path,
                workspace_root,
                search_root,
                matcher,
                cancel,
                out,
                limit,
            )?;
        } else {
            out.push(path);
        }
    }
    if pushed_local {
        matcher.pop();
    }
    Ok(())
}

fn normalize_slashes(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

pub(crate) fn glob_matches(pattern: &str, path: &str) -> bool {
    let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let path_segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    match_segments(&pat_segs, &path_segs)
}

fn match_segments(pat: &[&str], path: &[&str]) -> bool {
    let mut dp = vec![false; path.len() + 1];
    dp[0] = true;
    for &p in pat {
        let mut next = vec![false; path.len() + 1];
        if p == "**" {
            let mut seen = false;
            for j in 0..=path.len() {
                seen |= dp[j];
                next[j] = seen;
            }
        } else {
            for j in 0..path.len() {
                if dp[j] && wildcard_match(p, path[j]) {
                    next[j + 1] = true;
                }
            }
        }
        dp = next;
    }
    dp[path.len()]
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;

    while ti < t.len() {
        if pi < p.len() && p[pi] == '?' {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '[' {
            if let Some((matched, next_pi)) = match_char_class(&p[pi..], t[ti]) {
                if matched {
                    pi += next_pi;
                    ti += 1;
                    continue;
                }
            } else if p[pi] == t[ti] {
                pi += 1;
                ti += 1;
                continue;
            }
            if let Some((star_pi, star_ti)) = star {
                pi = star_pi + 1;
                let next_ti = star_ti + 1;
                star = Some((star_pi, next_ti));
                ti = next_ti;
            } else {
                return false;
            }
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some((star_pi, star_ti)) = star {
            pi = star_pi + 1;
            let next_ti = star_ti + 1;
            star = Some((star_pi, next_ti));
            ti = next_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn match_char_class(pat: &[char], ch: char) -> Option<(bool, usize)> {
    debug_assert_eq!(pat.first(), Some(&'['));
    let mut idx = 1usize;
    if idx >= pat.len() {
        return None;
    }
    let negated = pat[idx] == '!' || pat[idx] == '^';
    if negated {
        idx += 1;
    }
    let mut matched = false;
    let mut closed = false;
    let body_start = idx;
    while idx < pat.len() {
        if pat[idx] == ']' && idx > body_start {
            closed = true;
            idx += 1;
            break;
        }
        if idx + 2 < pat.len() && pat[idx + 1] == '-' && pat[idx + 2] != ']' {
            let start = pat[idx];
            let end = pat[idx + 2];
            if start <= ch && ch <= end {
                matched = true;
            }
            idx += 3;
        } else {
            if pat[idx] == ch {
                matched = true;
            }
            idx += 1;
        }
    }
    if !closed {
        return None;
    }
    Some((if negated { !matched } else { matched }, idx))
}

fn line_matches(pattern: &str, line: &str, case_insensitive: bool) -> bool {
    let (haystack, needle_buf);
    let (line_cmp, pat_cmp): (&str, &str) = if case_insensitive {
        haystack = line.to_lowercase();
        needle_buf = pattern.to_lowercase();
        (&haystack, &needle_buf)
    } else {
        (line, pattern)
    };

    pat_cmp
        .split('|')
        .filter(|alt| !alt.is_empty())
        .any(|alt| match_single_clause(alt, line_cmp))
}

fn match_single_clause(clause: &str, line: &str) -> bool {
    let (anchored_start, rest) = match clause.strip_prefix('^') {
        Some(r) => (true, r),
        None => (false, clause),
    };
    let (anchored_end, core) = match rest.strip_suffix('$') {
        Some(c) => (true, c),
        None => (false, rest),
    };

    let parts: Vec<&str> = core.split(".*").collect();
    if parts.len() == 1 {
        let needle = parts[0];
        return match (anchored_start, anchored_end) {
            (true, true) => line == needle,
            (true, false) => line.starts_with(needle),
            (false, true) => line.ends_with(needle),
            (false, false) => line.contains(needle),
        };
    }

    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if idx == 0 && anchored_start {
            if !line.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if idx == parts.len() - 1 && anchored_end {
            return line[pos..].ends_with(part);
        } else if let Some(found) = line[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::{glob_matches, GlobTool, GrepTool};
    use crate::test_support::TempWorkspace;
    use crate::tools::{Tool, ToolContext};
    use crate::workspace::Workspace;

    fn ctx() -> ToolContext {
        let (tx, _rx) = mpsc::channel(4);
        ToolContext::new(CancellationToken::new(), tx)
    }

    #[test]
    fn glob_matches_double_star_and_single_wildcards() {
        assert!(glob_matches("**/*.rs", "src/main.rs"));
        assert!(glob_matches("**/*.rs", "main.rs"));
        assert!(!glob_matches("**/*.rs", "src/main.go"));
        assert!(glob_matches("src/?.rs", "src/a.rs"));
        assert!(!glob_matches("src/?.rs", "src/ab.rs"));
    }

    #[tokio::test]
    async fn glob_and_grep_find_workspace_files_and_reject_escapes() {
        let temp = TempWorkspace::new();
        fs::create_dir_all(temp.0.join("src")).unwrap();
        fs::write(
            temp.0.join("src/lib.rs"),
            "pub fn hello() {}\n// TODO: check\n",
        )
        .unwrap();
        fs::write(temp.0.join("README.md"), "Hello world\n").unwrap();
        fs::write(temp.0.join("bin.dat"), b"hello\0world").unwrap();

        let ws = Workspace::new(&temp.0).unwrap();
        let glob = GlobTool::new(ws.clone(), 16 * 1024);
        let grep = GrepTool::new(ws, 16 * 1024);

        let res = glob
            .execute(json!({"pattern": "**/*.rs"}), ctx())
            .await
            .unwrap();
        assert_eq!(res.content.trim(), "src/lib.rs");

        let res = grep
            .execute(
                json!({"pattern": "hello|TODO", "case_insensitive": true}),
                ctx(),
            )
            .await
            .unwrap();
        assert!(res.content.contains("src/lib.rs:1:"));
        assert!(res.content.contains("src/lib.rs:2:"));
        assert!(res.content.contains("README.md:1:"));
        assert!(!res.content.contains("bin.dat"));

        assert!(glob
            .execute(json!({"pattern": "*", "path": "../"}), ctx())
            .await
            .is_err());
        assert!(grep
            .execute(json!({"pattern": "x", "path": "../"}), ctx())
            .await
            .is_err());
    }

    #[tokio::test]
    async fn respects_gitignore_negation_anchored_nested_and_info_exclude() {
        let temp = TempWorkspace::new();
        fs::create_dir_all(temp.0.join(".git/info")).unwrap();
        fs::create_dir_all(temp.0.join("dist")).unwrap();
        fs::create_dir_all(temp.0.join("src")).unwrap();
        fs::create_dir_all(temp.0.join("sub")).unwrap();

        fs::write(
            temp.0.join(".gitignore"),
            "dist/\n*.log\n!important.log\n/only-root.txt\n",
        )
        .unwrap();
        fs::write(temp.0.join(".git/info/exclude"), "*.tmp\n").unwrap();
        fs::write(temp.0.join("src/.gitignore"), "*.gen.rs\n").unwrap();

        fs::write(temp.0.join("dist/bundle.js"), "needle").unwrap();
        fs::write(temp.0.join("debug.log"), "needle").unwrap();
        fs::write(temp.0.join("important.log"), "needle").unwrap();
        fs::write(temp.0.join("scratch.tmp"), "needle").unwrap();
        fs::write(temp.0.join("only-root.txt"), "needle").unwrap();
        fs::write(temp.0.join("sub/only-root.txt"), "needle").unwrap();
        fs::write(temp.0.join("src/keep.rs"), "needle").unwrap();
        fs::write(temp.0.join("src/types.gen.rs"), "needle").unwrap();
        fs::write(temp.0.join("src/sub.log"), "needle").unwrap();

        let ws = Workspace::new(&temp.0).unwrap();
        let glob = GlobTool::new(ws.clone(), 16 * 1024);
        let grep = GrepTool::new(ws, 16 * 1024);

        let all = glob
            .execute(json!({"pattern": "**/*"}), ctx())
            .await
            .unwrap();
        assert!(!all.content.contains("dist/bundle.js"), "{}", all.content);
        assert!(!all.content.contains("debug.log"), "{}", all.content);
        assert!(all.content.contains("important.log"), "{}", all.content);
        assert!(!all.content.contains("scratch.tmp"), "{}", all.content);
        assert!(
            !all.content.lines().any(|l| l == "only-root.txt"),
            "{}",
            all.content
        );
        assert!(all.content.contains("sub/only-root.txt"), "{}", all.content);
        assert!(all.content.contains("src/keep.rs"), "{}", all.content);
        assert!(!all.content.contains("src/types.gen.rs"), "{}", all.content);

        // Searching a subdirectory still honors root .gitignore (*.log) and src/.gitignore.
        let sub_grep = grep
            .execute(json!({"pattern": "needle", "path": "src"}), ctx())
            .await
            .unwrap();
        assert!(
            sub_grep.content.contains("src/keep.rs"),
            "{}",
            sub_grep.content
        );
        assert!(
            !sub_grep.content.contains("src/types.gen.rs"),
            "{}",
            sub_grep.content
        );
        assert!(
            !sub_grep.content.contains("src/sub.log"),
            "{}",
            sub_grep.content
        );

        let ws_files = super::collect_workspace_files(&temp.0, 200);
        assert!(ws_files.contains(&"src/keep.rs".to_owned()));
        assert!(!ws_files.contains(&"dist/bundle.js".to_owned()));
    }

    #[test]
    fn glob_matches_handles_repeated_doublestar_without_backtracking() {
        assert!(super::glob_matches("**/a.rs", "a.rs"));
        assert!(super::glob_matches("**/a.rs", "x/y/a.rs"));
        assert!(super::glob_matches("src/**/mod.rs", "src/mod.rs"));
        assert!(super::glob_matches("src/**/mod.rs", "src/a/b/mod.rs"));
        assert!(super::glob_matches("a/**", "a/b/c.rs"));
        assert!(!super::glob_matches(
            "**/**/**/**/**/**/**/**/**/**/missing.rs",
            &format!("{}/file.rs", vec!["a"; 30].join("/"))
        ));
    }
}
