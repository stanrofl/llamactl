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
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".hg", ".svn"];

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
            collect_files(&base, &base, &cancel, &mut files)?;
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
                collect_files(&target, &target, &cancel, &mut files)?;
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

fn collect_files(
    dir: &Path,
    search_root: &Path,
    cancel: &tokio_util::sync::CancellationToken,
    out: &mut Vec<PathBuf>,
) -> Result<()> {
    if cancel.is_cancelled() {
        bail!("search cancelled");
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if path != search_root && SKIP_DIRS.contains(&name.as_ref()) {
                continue;
            }
            collect_files(&path, search_root, cancel, out)?;
        } else if file_type.is_file() {
            out.push(path);
        }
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
    match (pat.first(), path.first()) {
        (None, None) => true,
        (Some(&"**"), _) => {
            match_segments(&pat[1..], path) || (!path.is_empty() && match_segments(pat, &path[1..]))
        }
        (Some(p), Some(s)) => wildcard_match(p, s) && match_segments(&pat[1..], &path[1..]),
        _ => false,
    }
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ti));
            pi += 1;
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
}
