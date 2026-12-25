use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::config::SandboxMode;

const MAX_INSTRUCTIONS_BYTES: usize = 32 * 1024;
const MAX_INSTRUCTION_FILE_BYTES: u64 = 512 * 1024;

struct GitInfo {
    root: PathBuf,
    branch: Option<String>,
}

fn format_sandbox_context(sandbox_mode: SandboxMode, os_sandbox_supported: bool) -> String {
    if sandbox_mode == SandboxMode::Off {
        "off (network enabled)".to_owned()
    } else if os_sandbox_supported {
        format!("{} (network disabled)", sandbox_mode.as_str())
    } else {
        format!(
            "{} (OS shell sandbox unavailable; network unrestricted)",
            sandbox_mode.as_str()
        )
    }
}

/// Builds the `<environment_context>` and discovered `AGENTS.md` instructions injected into
/// agent-mode LLM requests without altering the persisted `Session` system prompt.
pub fn build_agent_context(workspace_root: &Path, sandbox_mode: SandboxMode) -> String {
    build_agent_context_with_env(workspace_root, sandbox_mode, |name| env::var_os(name))
}

pub(crate) fn build_agent_context_with_env(
    workspace_root: &Path,
    sandbox_mode: SandboxMode,
    var: impl Fn(&str) -> Option<OsString>,
) -> String {
    let git = find_git_info(workspace_root);
    let shell = if cfg!(windows) { "pwsh" } else { "bash" };
    let sandbox_desc = format_sandbox_context(
        sandbox_mode,
        crate::tools::shell::sandbox::os_sandbox_supported(),
    );

    let mut out = String::new();
    out.push_str("<environment_context>\n");
    let _ = writeln!(out, "os: {} ({})", env::consts::OS, env::consts::ARCH);
    let _ = writeln!(out, "workspace_root: {}", workspace_root.display());
    let _ = writeln!(out, "shell: {shell}");
    let _ = writeln!(out, "sandbox_mode: {sandbox_desc}");
    if let Some(branch) = git.as_ref().and_then(|info| info.branch.as_deref()) {
        let _ = writeln!(out, "git_branch: {branch}");
    }
    out.push_str("</environment_context>");

    let instructions =
        discover_instructions(workspace_root, git.as_ref().map(|g| g.root.as_path()), var);
    let mut remaining = MAX_INSTRUCTIONS_BYTES;
    for (label, content) in instructions {
        if remaining == 0 {
            break;
        }
        let body = content.trim();
        if body.is_empty() {
            continue;
        }
        out.push_str("\n\n");
        if body.len() <= remaining {
            remaining -= body.len();
            let _ = write!(
                out,
                "<workspace_instructions path=\"{label}\">\n{body}\n</workspace_instructions>"
            );
        } else {
            let clipped = prefix_utf8(body, remaining);
            remaining = 0;
            let _ = write!(
                out,
                "<workspace_instructions path=\"{label}\">\n{clipped}\n[truncated]\n</workspace_instructions>"
            );
        }
    }

    out
}

fn find_git_info(workspace_root: &Path) -> Option<GitInfo> {
    for dir in workspace_root.ancestors() {
        let dot_git = dir.join(".git");
        let git_dir = if dot_git.is_dir() {
            Some(dot_git)
        } else if dot_git.is_file() {
            read_gitdir_pointer(dir, &dot_git)
        } else {
            None
        };
        if let Some(git_dir) = git_dir {
            let branch = read_git_branch(&git_dir);
            return Some(GitInfo {
                root: dir.to_path_buf(),
                branch,
            });
        }
    }
    None
}

fn read_gitdir_pointer(repo_dir: &Path, dot_git_file: &Path) -> Option<PathBuf> {
    let contents = fs::read_to_string(dot_git_file).ok()?;
    let raw = contents
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))?
        .trim();
    if raw.is_empty() {
        return None;
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        Some(repo_dir.join(path))
    }
}

fn read_git_branch(git_dir: &Path) -> Option<String> {
    let head = fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let trimmed = head.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(reference) = trimmed.strip_prefix("ref:") {
        let reference = reference.trim();
        let branch = reference.strip_prefix("refs/heads/").unwrap_or(reference);
        return (!branch.is_empty()).then(|| branch.to_owned());
    }
    let short: String = trimmed.chars().take(12).collect();
    (!short.is_empty()).then_some(short)
}

fn discover_instructions(
    workspace_root: &Path,
    git_root: Option<&Path>,
    var: impl Fn(&str) -> Option<OsString>,
) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut seen = HashSet::new();

    if let Some(global) = global_agents_path(var) {
        if let Some((canonical, text)) = read_instruction_file(&global) {
            if seen.insert(canonical) {
                found.push((global.display().to_string(), text));
            }
        }
    }

    let mut dirs = Vec::new();
    if let Some(root) = git_root.filter(|root| workspace_root.starts_with(root)) {
        for ancestor in workspace_root.ancestors() {
            dirs.push(ancestor.to_path_buf());
            if ancestor == root {
                break;
            }
        }
        dirs.reverse();
    } else {
        dirs.push(workspace_root.to_path_buf());
    }

    let label_base = git_root.unwrap_or(workspace_root);
    for dir in dirs {
        let candidate = ["AGENTS.override.md", "AGENTS.md"]
            .into_iter()
            .map(|name| dir.join(name))
            .find_map(|path| read_instruction_file(&path).map(|(canon, text)| (path, canon, text)));
        if let Some((path, canonical, text)) = candidate {
            if seen.insert(canonical) {
                let label = path
                    .strip_prefix(label_base)
                    .map(|rel| rel.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| path.display().to_string());
                found.push((label, text));
            }
        }
    }

    found
}

fn read_instruction_file(path: &Path) -> Option<(PathBuf, String)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_INSTRUCTION_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    if bytes.contains(&0) {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    if text.trim().is_empty() {
        return None;
    }
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    Some((canonical, text))
}

fn global_agents_path(var: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    #[cfg(windows)]
    let base = var("APPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| var("HOME").map(|home| PathBuf::from(home).join(".config")));
    base.filter(|base| base.is_absolute())
        .map(|base| base.join("cypher").join("AGENTS.md"))
}

fn prefix_utf8(text: &str, limit: usize) -> &str {
    let mut end = text.len().min(limit);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{build_agent_context_with_env, MAX_INSTRUCTIONS_BYTES};
    use crate::config::SandboxMode;
    use crate::test_support::TempWorkspace;

    #[test]
    fn includes_environment_context_and_git_branch() {
        let temp = TempWorkspace::new();
        fs::create_dir_all(temp.0.join(".git")).unwrap();
        fs::write(
            temp.0.join(".git/HEAD"),
            "ref: refs/heads/feat/quick-wins\n",
        )
        .unwrap();

        let ctx = build_agent_context_with_env(&temp.0, SandboxMode::WorkspaceWrite, |_| None);
        assert!(ctx.contains("<environment_context>"), "{ctx}");
        assert!(ctx.contains("sandbox_mode: workspace-write (network disabled)"));
        assert!(ctx.contains("git_branch: feat/quick-wins"));
        assert!(!ctx.contains("<workspace_instructions"));

        // Detached HEAD falls back to short hash.
        fs::write(
            temp.0.join(".git/HEAD"),
            "0123456789abcdef0123456789abcdef01234567\n",
        )
        .unwrap();
        let detached = build_agent_context_with_env(&temp.0, SandboxMode::Off, |_| None);
        assert!(detached.contains("sandbox_mode: off (network enabled)"));
        assert!(detached.contains("git_branch: 0123456789ab"));
    }

    #[test]
    fn discovers_global_and_cascading_agents_files_with_override_and_worktree() {
        let home = TempWorkspace::new();
        let repo = TempWorkspace::new();
        let sub = repo.0.join("crates/app");
        fs::create_dir_all(&sub).unwrap();

        // Simulate a linked git worktree (.git file pointing to a gitdir).
        let actual_gitdir = repo.0.join(".real-git/worktrees/app");
        fs::create_dir_all(&actual_gitdir).unwrap();
        fs::write(
            actual_gitdir.join("HEAD"),
            "ref: refs/heads/worktree-branch\n",
        )
        .unwrap();
        fs::write(
            repo.0.join(".git"),
            format!("gitdir: {}\n", actual_gitdir.display()),
        )
        .unwrap();

        let global_dir = home.0.join(".config/cypher");
        fs::create_dir_all(&global_dir).unwrap();
        fs::write(global_dir.join("AGENTS.md"), "global rule").unwrap();

        fs::write(repo.0.join("AGENTS.md"), "root rule").unwrap();
        fs::write(repo.0.join("AGENTS.override.md"), "root override").unwrap();
        fs::write(sub.join("AGENTS.md"), "sub rule").unwrap();

        let ctx = build_agent_context_with_env(&sub, SandboxMode::ReadOnly, |key| {
            #[cfg(windows)]
            let target = "APPDATA";
            #[cfg(not(windows))]
            let target = "HOME";
            #[cfg(windows)]
            let val = home.0.join(".config").into_os_string();
            #[cfg(not(windows))]
            let val = home.0.clone().into_os_string();
            (key == target).then_some(val)
        });

        assert!(ctx.contains("git_branch: worktree-branch"), "{ctx}");
        assert!(ctx.contains("global rule"), "{ctx}");
        assert!(ctx.contains("root override"), "{ctx}");
        assert!(!ctx.contains("root rule"), "{ctx}");
        assert!(ctx.contains("sub rule"), "{ctx}");

        let global_pos = ctx.find("global rule").unwrap();
        let root_pos = ctx.find("root override").unwrap();
        let sub_pos = ctx.find("sub rule").unwrap();
        assert!(global_pos < root_pos && root_pos < sub_pos);
    }

    #[test]
    fn caps_total_instructions_at_32_kib() {
        let temp = TempWorkspace::new();
        fs::write(temp.0.join("AGENTS.md"), "é".repeat(25_000)).unwrap();

        let ctx = build_agent_context_with_env(&temp.0, SandboxMode::WorkspaceWrite, |_| None);
        assert!(ctx.contains("[truncated]"));
        assert!(ctx.len() < MAX_INSTRUCTIONS_BYTES + 1024);
    }

    #[test]
    fn formats_sandbox_context_for_supported_and_unsupported_platforms() {
        use super::format_sandbox_context;

        assert_eq!(
            format_sandbox_context(SandboxMode::Off, true),
            "off (network enabled)"
        );
        assert_eq!(
            format_sandbox_context(SandboxMode::Off, false),
            "off (network enabled)"
        );
        assert_eq!(
            format_sandbox_context(SandboxMode::WorkspaceWrite, true),
            "workspace-write (network disabled)"
        );
        assert_eq!(
            format_sandbox_context(SandboxMode::ReadOnly, true),
            "read-only (network disabled)"
        );
        assert_eq!(
            format_sandbox_context(SandboxMode::WorkspaceWrite, false),
            "workspace-write (OS shell sandbox unavailable; network unrestricted)"
        );
        assert_eq!(
            format_sandbox_context(SandboxMode::ReadOnly, false),
            "read-only (OS shell sandbox unavailable; network unrestricted)"
        );
    }
}
