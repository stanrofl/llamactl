use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};

#[derive(Clone)]
pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = canonical(root.as_ref()).context("cannot resolve workspace root")?;
        if !root.is_dir() {
            bail!("workspace root must be a directory");
        }
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn resolve_existing(&self, path: &Path) -> Result<PathBuf> {
        let resolved = canonical(&self.candidate(path)?).context("file does not exist")?;
        self.within_root(resolved)
    }

    pub fn resolve_existing_unconfined(&self, path: &Path) -> Result<PathBuf> {
        let candidate = self.unconfined_candidate(path)?;
        canonical(&candidate).context("file does not exist")
    }

    pub fn resolve_new_file(&self, path: &Path) -> Result<PathBuf> {
        let candidate = self.candidate(path)?;
        let name = candidate
            .file_name()
            .context("file path must have a name")?;
        #[cfg(windows)]
        if !is_plain_name(name) {
            bail!("file name is reserved or invalid on Windows");
        }
        let parent = canonical(candidate.parent().context("file path must have a parent")?)
            .context("parent directory does not exist")?;
        let target = self.within_root(parent)?.join(name);
        match fs::symlink_metadata(&target) {
            Ok(_) => bail!("file already exists"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(target),
            Err(error) => Err(error).context("cannot inspect file path"),
        }
    }

    pub fn resolve_new_file_unconfined(&self, path: &Path) -> Result<PathBuf> {
        let candidate = self.unconfined_candidate(path)?;
        let name = candidate
            .file_name()
            .context("file path must have a name")?;
        #[cfg(windows)]
        if !is_plain_name(name) {
            bail!("file name is reserved or invalid on Windows");
        }
        let parent = canonical(candidate.parent().context("file path must have a parent")?)
            .context("parent directory does not exist")?;
        let target = parent.join(name);
        match fs::symlink_metadata(&target) {
            Ok(_) => bail!("file already exists"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(target),
            Err(error) => Err(error).context("cannot inspect file path"),
        }
    }

    fn unconfined_candidate(&self, path: &Path) -> Result<PathBuf> {
        if path.as_os_str().is_empty() {
            bail!("invalid path: empty path");
        }
        if path.is_absolute() {
            Ok(path.to_path_buf())
        } else {
            Ok(self.root.join(path))
        }
    }

    fn candidate(&self, path: &Path) -> Result<PathBuf> {
        if path.as_os_str().is_empty()
            || path
                .components()
                .any(|part| matches!(part, Component::ParentDir))
        {
            bail!("invalid workspace path: traversal or empty path");
        }
        if path.is_absolute() {
            Ok(path.to_path_buf())
        } else if path
            .components()
            .any(|part| matches!(part, Component::RootDir | Component::Prefix(_)))
        {
            bail!("invalid workspace path: rooted or drive-relative path");
        } else {
            Ok(self.root.join(path))
        }
    }

    fn within_root(&self, path: PathBuf) -> Result<PathBuf> {
        if !path_within_root(&self.root, &path) {
            bail!("path escapes workspace root");
        }
        Ok(path)
    }
}

#[cfg(windows)]
pub(crate) fn path_within_root(root: &Path, candidate: &Path) -> bool {
    strip_verbatim_disk(candidate).starts_with(strip_verbatim_disk(root))
}

#[cfg(not(windows))]
pub(crate) fn path_within_root(root: &Path, candidate: &Path) -> bool {
    candidate.starts_with(root)
}

#[cfg(windows)]
pub(crate) fn relative_to_root(root: &Path, candidate: &Path) -> Option<PathBuf> {
    strip_verbatim_disk(candidate)
        .strip_prefix(strip_verbatim_disk(root))
        .ok()
        .map(Path::to_path_buf)
}

#[cfg(not(windows))]
pub(crate) fn relative_to_root(root: &Path, candidate: &Path) -> Option<PathBuf> {
    candidate.strip_prefix(root).ok().map(Path::to_path_buf)
}

pub(crate) fn canonical_simplified(path: &Path) -> std::io::Result<PathBuf> {
    canonical(path)
}

#[cfg(windows)]
fn strip_verbatim_disk(path: &Path) -> PathBuf {
    use std::path::Prefix;

    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return path.to_path_buf();
    };
    let Prefix::VerbatimDisk(drive) = prefix.kind() else {
        return path.to_path_buf();
    };
    let mut plain = PathBuf::from(format!("{}:\\", char::from(drive)));
    for component in components {
        if !matches!(component, Component::RootDir) {
            plain.push(component);
        }
    }
    plain
}

fn canonical(path: &Path) -> std::io::Result<PathBuf> {
    path.canonicalize().map(simplify)
}

// `canonicalize` returns `\\?\C:\...` on Windows, which cmd.exe and many tools reject as a cwd.
#[cfg(windows)]
fn simplify(path: PathBuf) -> PathBuf {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Prefix;

    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return path;
    };
    let Prefix::VerbatimDisk(drive) = prefix.kind() else {
        return path;
    };
    let mut plain = PathBuf::from(format!("{}:\\", char::from(drive)));
    for component in components {
        match component {
            Component::RootDir => {}
            Component::Normal(name) if is_plain_name(name) => plain.push(name),
            _ => return path,
        }
    }
    // Longer plain paths hit MAX_PATH limits, so they keep the verbatim form.
    if plain.as_os_str().encode_wide().count() < 260 {
        plain
    } else {
        path
    }
}

#[cfg(not(windows))]
fn simplify(path: PathBuf) -> PathBuf {
    path
}

#[cfg(windows)]
fn is_plain_name(name: &std::ffi::OsStr) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    let reserved = matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || match (stem.get(..3), stem.get(3..)) {
        (Some("COM" | "LPT"), Some(number)) => {
            matches!(number, "¹" | "²" | "³")
                || (number.len() == 1 && number.as_bytes()[0].is_ascii_digit())
        }
        _ => false,
    };
    !name.is_empty() && !name.ends_with(['.', ' ']) && !reserved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempWorkspace;

    #[test]
    fn allows_workspace_files_and_rejects_traversal() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        fs::write(temp.0.join("existing.txt"), "text").unwrap();
        assert_eq!(
            workspace
                .resolve_existing(Path::new("existing.txt"))
                .unwrap(),
            workspace.root().join("existing.txt")
        );
        assert_eq!(
            workspace.resolve_new_file(Path::new("new.txt")).unwrap(),
            workspace.root().join("new.txt")
        );
        assert!(workspace
            .resolve_existing(Path::new("../outside.txt"))
            .is_err());
        assert!(workspace
            .resolve_new_file(Path::new("../outside.txt"))
            .is_err());
        assert!(workspace
            .resolve_new_file(Path::new("existing.txt"))
            .is_err());
    }

    #[test]
    fn rejects_symlinks_outside_the_workspace() {
        let temp = TempWorkspace::new();
        let outside = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        let external_file = outside.0.join("secret.txt");
        fs::write(&external_file, "secret").unwrap();
        let file_link = temp.0.join("secret.txt");

        #[cfg(unix)]
        let link = std::os::unix::fs::symlink(&external_file, &file_link);
        #[cfg(windows)]
        let link = std::os::windows::fs::symlink_file(&external_file, &file_link);
        if let Err(error) = link {
            if cfg!(windows)
                && (error.kind() == std::io::ErrorKind::PermissionDenied
                    || error.raw_os_error() == Some(1314))
            {
                eprintln!(
                    "symlink creation requires Windows developer mode; skipping symlink test"
                );
                return;
            }
            panic!("cannot create file symlink: {error}");
        }
        assert!(workspace.resolve_existing(Path::new("secret.txt")).is_err());
        assert!(workspace.resolve_new_file(Path::new("secret.txt")).is_err());

        let dir_link = temp.0.join("linked");
        #[cfg(unix)]
        let link = std::os::unix::fs::symlink(&outside.0, &dir_link);
        #[cfg(windows)]
        let link = std::os::windows::fs::symlink_dir(&outside.0, &dir_link);
        link.expect("create directory symlink");
        assert!(workspace
            .resolve_new_file(Path::new("linked/new.txt"))
            .is_err());
    }

    #[cfg(windows)]
    #[test]
    fn uses_plain_windows_paths_and_rejects_device_names() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        fs::write(temp.0.join("file.txt"), "text").unwrap();
        let resolved = workspace.resolve_existing(Path::new("file.txt")).unwrap();
        for path in [workspace.root(), resolved.as_path()] {
            assert!(
                !path.to_string_lossy().starts_with(r"\\?\"),
                "{}",
                path.display()
            );
        }
        let verbatim = format!(r"\\?\{}", resolved.display());
        assert_eq!(
            workspace.resolve_existing(Path::new(&verbatim)).unwrap(),
            resolved
        );
        for name in ["CON", "nul.txt", "com1", "LPT¹", "trailing.", "space "] {
            assert!(
                workspace.resolve_new_file(Path::new(name)).is_err(),
                "{name}"
            );
        }
        assert!(workspace.resolve_new_file(Path::new("console.txt")).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn rejects_junctions_outside_the_workspace() {
        use std::process::Command;

        let temp = TempWorkspace::new();
        let outside = TempWorkspace::new();
        let junction = temp.0.join("linked");
        let status = Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&outside.0)
            .status()
            .expect("create directory junction");
        assert!(status.success());
        fs::write(outside.0.join("secret.txt"), "secret").unwrap();
        let workspace = Workspace::new(&temp.0).unwrap();
        assert!(workspace
            .resolve_existing(Path::new("linked/secret.txt"))
            .is_err());
        assert!(workspace
            .resolve_new_file(Path::new("linked/new.txt"))
            .is_err());
        fs::remove_dir(&junction).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn allows_long_verbatim_paths_within_simplified_workspace_root() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        assert!(!workspace.root().to_string_lossy().starts_with(r"\\?\"));

        let deep_dir = temp
            .0
            .join("a".repeat(80))
            .join("b".repeat(80))
            .join("c".repeat(80));
        fs::create_dir_all(&deep_dir).unwrap();
        let rel_new = PathBuf::from("a".repeat(80))
            .join("b".repeat(80))
            .join("c".repeat(80))
            .join("deep.txt");
        let resolved_new = workspace.resolve_new_file(&rel_new).unwrap();
        assert!(resolved_new.to_string_lossy().starts_with(r"\\?\"));

        fs::write(&resolved_new, "deep").unwrap();
        let resolved_existing = workspace.resolve_existing(&rel_new).unwrap();
        assert_eq!(resolved_existing, resolved_new);

        let outside = TempWorkspace::new();
        let outside_deep = outside.0.join("x".repeat(250));
        assert!(workspace.resolve_existing(&outside_deep).is_err());
    }

    #[test]
    fn relative_to_root_returns_relative_subpath() {
        let temp = TempWorkspace::new();
        let workspace = Workspace::new(&temp.0).unwrap();
        let nested = workspace.root().join(".git").join("config");
        assert_eq!(
            relative_to_root(workspace.root(), &nested),
            Some(PathBuf::from(".git").join("config"))
        );
        let outside = TempWorkspace::new();
        assert_eq!(relative_to_root(workspace.root(), &outside.0), None);
    }
}
