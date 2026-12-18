use std::env;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{bail, Result};
use tokio::process::Command;

use super::{SandboxPolicy, SandboxRunner};

const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

pub struct MacosSandboxRunner;

impl SandboxRunner for MacosSandboxRunner {
    fn command(&self, program: &str, args: &[&str], policy: &SandboxPolicy) -> Result<Command> {
        let profile = build_seatbelt_profile(policy)?;
        let mut command = Command::new(SANDBOX_EXEC);
        command.arg("-p").arg(profile).arg(program).args(args);
        if policy.allow_write {
            let needs_tmp = env::var_os("TMPDIR")
                .map(std::path::PathBuf::from)
                .is_none_or(|tmp| {
                    !tmp.starts_with(&policy.workspace_root)
                        && !tmp.starts_with("/tmp")
                        && !tmp.starts_with("/private/tmp")
                });
            if needs_tmp {
                command.env("TMPDIR", "/tmp");
            }
        }
        Ok(command)
    }
}

fn build_seatbelt_profile(policy: &SandboxPolicy) -> Result<String> {
    let workspace = policy
        .workspace_root
        .canonicalize()
        .unwrap_or_else(|_| policy.workspace_root.clone());
    let workspace_esc = escape_sbpl_path(&workspace)?;

    let mut read_subpaths = vec![
        "/System".to_owned(),
        "/usr".to_owned(),
        "/bin".to_owned(),
        "/sbin".to_owned(),
        "/Library".to_owned(),
        "/opt/homebrew".to_owned(),
        "/private/var".to_owned(),
        "/private/etc".to_owned(),
        "/etc".to_owned(),
        "/var".to_owned(),
        "/dev".to_owned(),
        "/tmp".to_owned(),
        "/private/tmp".to_owned(),
        "/Applications".to_owned(),
    ];

    if let Some(home) = env::var_os("HOME").map(std::path::PathBuf::from) {
        for sub in [
            ".rustup",
            ".cargo/bin",
            ".cargo/registry",
            ".cargo/git",
            ".local/bin",
            ".config/git",
            ".nvm",
            ".pyenv",
            ".asdf",
            ".volta",
            ".fnm",
        ] {
            read_subpaths.push(escape_sbpl_path(&home.join(sub))?);
        }
    }
    read_subpaths.push(workspace_esc.clone());

    let mut profile = String::from(
        "(version 1)\n\
         (deny default)\n\
         (import \"bsd.sb\")\n\
         (allow process-exec process-fork process-info*)\n\
         (allow signal (target same-sandbox))\n\
         (allow file-read-metadata)\n\
         (allow file-read*\n",
    );
    for path in read_subpaths {
        let _ = writeln!(profile, "    (subpath \"{path}\")");
    }
    if let Some(home) = env::var_os("HOME").map(std::path::PathBuf::from) {
        let gitconfig = escape_sbpl_path(&home.join(".gitconfig"))?;
        let _ = writeln!(profile, "    (literal \"{gitconfig}\")");
    }
    profile.push_str(")\n");

    profile.push_str(
        "(allow file-write*\n\
         \x20   (literal \"/dev/null\")\n\
         \x20   (literal \"/dev/tty\")\n",
    );
    if policy.allow_write {
        let _ = writeln!(profile, "    (subpath \"{workspace_esc}\")");
        profile.push_str("    (subpath \"/tmp\")\n");
        profile.push_str("    (subpath \"/private/tmp\")\n");
    }
    profile.push_str(")\n");

    if policy.allow_write {
        let workspace_regex = escape_sbpl_regex(&workspace)?;
        let mut git_deny_subpaths = vec![escape_sbpl_path(&workspace.join(".git"))?];
        if let Some(gitdir) = worktree_gitdir_within_workspace(&workspace) {
            git_deny_subpaths.push(escape_sbpl_path(&gitdir)?);
        }
        profile.push_str("(deny file-write*\n");
        let _ = writeln!(
            profile,
            "    (regex #\"^{workspace_regex}(/.*)?/\\.[gG][iI][tT](/|$)\")"
        );
        let _ = writeln!(profile, "    (literal \"{}\")", git_deny_subpaths[0]);
        for subpath in git_deny_subpaths {
            let _ = writeln!(profile, "    (subpath \"{subpath}\")");
        }
        profile.push_str(")\n");
    }

    if policy.allow_network {
        profile.push_str("(allow network*)\n");
    } else {
        profile.push_str("(deny network*)\n");
    }

    Ok(profile)
}

fn worktree_gitdir_within_workspace(workspace: &Path) -> Option<std::path::PathBuf> {
    let dot_git = workspace.join(".git");
    if !dot_git.is_file() {
        return None;
    }
    let contents = std::fs::read_to_string(&dot_git).ok()?;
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
    let canonical = candidate.canonicalize().ok()?;
    canonical.starts_with(workspace).then_some(canonical)
}

fn escape_sbpl_path(path: &Path) -> Result<String> {
    let text = path.to_string_lossy();
    if text.contains('\0') {
        bail!("path contains NUL byte");
    }
    Ok(text.replace('\\', "\\\\").replace('"', "\\\""))
}

fn escape_sbpl_regex(path: &Path) -> Result<String> {
    let text = path.to_string_lossy();
    if text.contains('\0') {
        bail!("path contains NUL byte");
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' => {
                out.push('\\');
                out.push(ch);
            }
            '"' => out.push_str("\\\""),
            _ => out.push(ch),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::build_seatbelt_profile;
    use crate::test_support::TempWorkspace;
    use crate::tools::shell::sandbox::SandboxPolicy;

    #[test]
    fn workspace_write_profile_denies_writes_to_dot_git() {
        let temp = TempWorkspace::new();
        let special = temp.0.join("dir+name[1].test");
        std::fs::create_dir_all(&special).unwrap();
        let policy = SandboxPolicy {
            workspace_root: special,
            allow_network: false,
            allow_write: true,
        };
        let profile = build_seatbelt_profile(&policy).unwrap();
        assert!(
            profile.contains("(allow signal (target same-sandbox))"),
            "{profile}"
        );
        assert!(
            !profile.contains("(allow process-exec process-fork signal"),
            "{profile}"
        );
        assert!(
            profile.contains("/.local/bin\")") || std::env::var_os("HOME").is_none(),
            "{profile}"
        );
        assert!(!profile.contains("/.local\")"), "{profile}");
        assert!(!profile.contains("/.cargo\")"), "{profile}");
        assert!(profile.contains("(deny file-write*"), "{profile}");
        assert!(profile.contains("/.git\")"), "{profile}");
        assert!(
            profile.contains(r#"(regex #"^"#)
                && profile.contains(r"dir\+name\[1\]\.test(/.*)?/\.[gG][iI][tT](/|$)")
                && profile.contains(r#"")"#),
            "{profile}"
        );
    }
}
