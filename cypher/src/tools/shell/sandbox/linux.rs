use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::sync::{Mutex, Once};

use anyhow::{Context, Result};
use landlock::{
    path_beneath_rules, Access, AccessFs, PathBeneath, PathFd, Ruleset, RulesetAttr,
    RulesetCreatedAttr, RulesetStatus, Scope, ABI,
};
use seccompiler::{
    BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
    SeccompRule,
};
use tokio::process::Command;

use super::{SandboxPolicy, SandboxRunner};

pub struct LinuxSandboxRunner;

impl SandboxRunner for LinuxSandboxRunner {
    fn command(&self, program: &str, args: &[&str], policy: &SandboxPolicy) -> Result<Command> {
        static NON_DUMPABLE: Once = Once::new();
        NON_DUMPABLE.call_once(|| {
            // Prevent same-UID sandboxed children from reading /proc/$PPID/environ while keeping /proc readable.
            unsafe {
                libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0);
            }
        });

        let ruleset = build_landlock_ruleset(policy)?;
        let bpf = if policy.allow_network {
            None
        } else {
            Some(build_network_filter()?)
        };

        let mut command = Command::new(program);
        command.args(args);
        if policy.allow_write {
            let needs_tmp = env::var_os("TMPDIR").map(PathBuf::from).is_none_or(|tmp| {
                !tmp.starts_with(&policy.workspace_root) && !tmp.starts_with("/tmp")
            });
            if needs_tmp {
                command.env("TMPDIR", "/tmp");
            }
        }

        let ruleset = Mutex::new(Some(ruleset));
        // SAFETY: `pre_exec` runs between `fork` and `exec`. All ruleset construction and BPF
        // compilation occurred above in the parent; inside `pre_exec` we only invoke kernel
        // syscalls via `restrict_self()` and `apply_filter()` and return raw errno values
        // without allocating or blocking.
        unsafe {
            command.pre_exec(move || {
                let Ok(mut guard) = ruleset.try_lock() else {
                    return Err(std::io::Error::from_raw_os_error(libc::EPERM));
                };
                if let Some(rs) = guard.take() {
                    let status = rs
                        .restrict_self()
                        .map_err(|_| std::io::Error::from_raw_os_error(libc::EPERM))?;
                    if status.ruleset == RulesetStatus::NotEnforced {
                        return Err(std::io::Error::from_raw_os_error(libc::ENOSYS));
                    }
                }
                if let Some(ref program) = bpf {
                    seccompiler::apply_filter(program)
                        .map_err(|_| std::io::Error::from_raw_os_error(libc::EPERM))?;
                }
                Ok(())
            });
        }

        Ok(command)
    }
}

fn build_landlock_ruleset(policy: &SandboxPolicy) -> Result<landlock::RulesetCreated> {
    let abi = ABI::V6;
    let access_all = AccessFs::from_all(abi);
    let access_read = AccessFs::from_read(abi);

    let mut ruleset = Ruleset::default()
        .handle_access(access_all)
        .context("cannot configure Landlock access mask")?;
    if !policy.allow_network {
        ruleset = ruleset
            .scope(Scope::AbstractUnixSocket)
            .context("cannot configure Landlock abstract unix socket scope")?;
    }
    let mut ruleset = ruleset.create().context("cannot create Landlock ruleset")?;

    let mut read_paths: Vec<PathBuf> = [
        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/etc", "/proc", "/dev", "/sys",
        "/opt", "/var", "/run",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect();

    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        for sub in [
            ".rustup",
            ".cargo/bin",
            ".cargo/registry",
            ".cargo/git",
            ".local/bin",
            ".config/git",
            ".gitconfig",
            ".nvm",
            ".pyenv",
            ".asdf",
            ".volta",
            ".fnm",
        ] {
            read_paths.push(home.join(sub));
        }
    }

    if !policy.allow_write {
        read_paths.push(PathBuf::from("/tmp"));
        read_paths.push(policy.workspace_root.clone());
    }

    let existing_read: Vec<PathBuf> = read_paths.into_iter().filter(|p| p.exists()).collect();
    ruleset = ruleset
        .add_rules(path_beneath_rules(&existing_read, access_read))
        .context("cannot add Landlock read rules")?;

    for dev in ["/dev/null", "/dev/tty", "/dev/zero"] {
        if let Ok(fd) = PathFd::new(dev) {
            ruleset = ruleset
                .add_rule(PathBeneath::new(
                    fd,
                    AccessFs::WriteFile | AccessFs::Truncate,
                ))
                .context("cannot add Landlock device write rule")?;
        }
    }

    if policy.allow_write {
        // Landlock grants allow-only recursive PathBeneath rules, so unlike macOS Seatbelt it
        // cannot carve out a read-only .git subtree beneath a writable workspace without mount
        // namespaces. Editor-level .git write protection still enforces approval on Linux.
        let mut write_paths = vec![policy.workspace_root.clone()];
        let tmp = PathBuf::from("/tmp");
        if tmp.exists() {
            write_paths.push(tmp);
        }
        let existing_write: Vec<PathBuf> = write_paths.into_iter().filter(|p| p.exists()).collect();
        ruleset = ruleset
            .add_rules(path_beneath_rules(&existing_write, access_all))
            .context("cannot add Landlock write rules")?;
    }

    Ok(ruleset)
}

fn build_network_filter() -> Result<BpfProgram> {
    let mut rules: BTreeMap<i64, Vec<SeccompRule>> = BTreeMap::new();
    let blocked_domains = [
        libc::AF_INET as u64,
        libc::AF_INET6 as u64,
        libc::AF_PACKET as u64,
    ];
    let socket_rules: Vec<SeccompRule> = blocked_domains
        .into_iter()
        .map(|domain| {
            SeccompRule::new(vec![SeccompCondition::new(
                0,
                SeccompCmpArgLen::Dword,
                SeccompCmpOp::Eq,
                domain,
            )?])
        })
        .collect::<std::result::Result<_, _>>()
        .context("cannot build seccomp socket rules")?;
    rules.insert(libc::SYS_socket, socket_rules);
    // Block io_uring so IORING_OP_SOCKET cannot bypass the SYS_socket filter on Linux 5.19+.
    rules.insert(libc::SYS_io_uring_setup, vec![]);

    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM as u32),
        env::consts::ARCH
            .try_into()
            .context("unsupported architecture for seccomp")?,
    )
    .context("cannot construct seccomp filter")?;

    filter.try_into().context("cannot compile seccomp BPF")
}
