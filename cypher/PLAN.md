# Cypher Implementation Plan

This plan tracks the work needed to bring `cypher` from its current baseline to full feature parity with the target design, adapted to the existing single-crate layout and leaving Windows OS-level sandboxing out of scope for now.

## 1. Current Architecture & Baseline

`cypher` is a single-crate Rust binary (`Cargo.toml`) organized into focused modules under `src/`:

```text
src/
├── main.rs                     # Tokio entrypoint
├── lib.rs
├── cli.rs                      # Hand-rolled CLI parser, headless runner, TUI launcher
├── config.rs                   # TOML loader (~/.config/cypher/cypher.toml) + CYPHER_* env & CLI overrides
├── workspace.rs                # Canonical path containment (blocks .., out-of-root symlinks/junctions)
├── agent/
│   ├── mod.rs
│   ├── events.rs               # AgentEvent / AgentError / call formatting
│   ├── runtime.rs              # Turn loop, tool dispatch, cancellation, static Approver trait
│   └── session.rs              # In-memory history + byte-budget trimming (fit_history)
├── llm/
│   ├── mod.rs                  # LlmProvider trait, Message, CompletionDelta
│   └── chat_completions.rs     # Reqwest (rustls-tls) + eventsource-stream /v1/chat/completions SSE client
├── tools/
│   ├── mod.rs                  # Tool trait, ToolRegistry, ToolContext, output streaming
│   ├── editor.rs               # view, create, str_replace, insert with atomic temp-file writes
│   └── shell/mod.rs            # Persistent bash (Unix) / pwsh (Windows) worker with timeouts & output caps
└── tui/
    ├── mod.rs                  # Ratatui alternate-screen tokio::select! loop + /clear
    ├── app.rs                  # Transcript state, key handling, y/n approval, PgUp/PgDn scroll
    └── ui.rs                   # Header, wrapped transcript, single-line task input, status footer
```

### Already Implemented Baseline
- [x] **Streaming LLM Client (`src/llm/chat_completions.rs`):** `rustls-tls` HTTP client, `/v1/chat/completions` SSE streaming (text, reasoning, incremental tool calls), strict `base_url` validation (no credentials/queries/telemetry).
- [x] **Configuration (`src/config.rs`, `src/cli.rs`):** `~/.config/cypher/cypher.toml` + `config.toml` next to binary, `CYPHER_*` env vars, CLI flags (`--model`, `--base-url`, `--root`, `--confirm`, etc.), `deny_unknown_fields`.
- [x] **Core Tools (`src/tools/editor.rs`, `src/tools/shell/mod.rs`, `src/workspace.rs`):** Line-numbered `view`, `create`, `str_replace`, `insert` confined to `Workspace`; persistent `bash`/`pwsh` shell with timeouts and `max_tool_output_bytes` (16 KB) truncation.
- [x] **Agent Loop & Basic TUI (`src/agent/`, `src/tui/`):** `tokio::select!` TUI loop, cancellation (`Ctrl-C`), basic `y`/`n` approval (`--confirm`), `/clear` command, headless mode.
- [x] **Cross-Platform CI (`Cargo.toml`, `.cargo/config.toml`, `.github/workflows/release.yml`):** `fmt`, `clippy`, `cargo test` on Linux/macOS/Windows; release binaries for `x86_64-unknown-linux-musl`, `aarch64-apple-darwin`, and `x86_64-pc-windows-msvc`.

---

## 2. Remaining Implementation Phases

### Phase 1: Plaintext Session Persistence & Resume (~1–2 days)
- [x] Add JSONL session logging in `src/agent/session.rs`, writing full uncompacted turns and tool results to `~/.local/share/cypher/sessions/<timestamp>.jsonl` (with `0600` file permissions on Unix).
- [x] Add `--resume [PATH|ID]` (and `--list-sessions` or latest-session resolution) in `src/cli.rs` to reload a prior session's history into `Session`.
- [x] Ensure compaction (Phase 3) only mutates in-memory `Session::history` while preserving the full uncompacted append-only `.jsonl` log on disk.

### Phase 2: OS-Level Sandboxing — macOS & Linux (~4–6 days)
Windows OS-level sandboxing is intentionally out of scope (`sandbox_mode = "off"` or approval-only on `cfg(windows)`).

- [x] **Configuration & Policy:**
  - [x] Add `sandbox_mode` (`read-only | workspace-write | off`, default `workspace-write`) to `Config` in `src/config.rs` and `--sandbox` to `src/cli.rs`.
  - [x] Define `SandboxPolicy` and a `SandboxRunner` trait in a new `src/tools/shell/sandbox/` module (with `macos.rs`, `linux.rs`, and a no-op fallback on Windows):
    ```rust
    pub struct SandboxPolicy {
        pub workspace_root: PathBuf,
        pub allow_network: bool, // false by default
        pub allow_write: bool,   // false in read-only, true in workspace-write
    }
    ```
- [x] **macOS Backend (`cfg(target_os = "macos")`):**
  - [x] Generate a dynamic Seatbelt (`.sb`) profile granting read-only access to system/toolchain paths (`/System`, `/usr`, `/bin`, `/opt/homebrew`, `$HOME/.rustup`, `$HOME/.cargo`, etc.), denying `(network*)` by default, and allowing `(file-write*)` strictly inside `workspace_root` and `/tmp`.
  - [x] Spawn commands via `/usr/bin/sandbox-exec -p <profile> /bin/bash -c <cmd>`.
- [x] **Linux Backend (`cfg(target_os = "linux")`):**
  - [x] Implement confinement using either `landlock` + `seccompiler` in `Command::pre_exec` (zero external dependencies) or `bwrap --ro-bind / / --bind <workspace> <workspace> --tmpfs /tmp --unshare-net --die-with-parent`.
- [x] **Persistent Shell & Dynamic Escalation:**
  - [x] Address the persistent `bash` worker limitation in `src/tools/shell/mod.rs`: a sandboxed persistent shell cannot relax its Seatbelt/Landlock/seccomp ruleset mid-lifetime. Keep the persistent worker under the active sandbox policy for normal calls, and spawn an escalated one-off command (or dedicated relaxed worker) when the user grants an exception.
  - [x] Upgrade `Approver` (`src/agent/runtime.rs`) and `ToolResponse`/`ToolError` (`src/tools/mod.rs`) from static pre-call `bool` approval to support:
    - Post-failure escalation when a sandboxed shell command fails with `EPERM`/`EACCES` (or when `Editor` is asked for an out-of-workspace path).
    - Three-way decisions: `AllowOnce`, `AllowForSession` (tracked per command/path pattern in the session), and `Deny`.

### Phase 3: Token-Aware LLM Context Compaction (~2–3 days)
- [x] **Token Accounting:**
  - [x] Extend `CompletionDelta` (`src/llm/mod.rs`) and SSE parsing (`src/llm/chat_completions.rs`) to capture `usage.prompt_tokens` when reported by the server, falling back to `chars / 3.5` when omitted.
  - [x] Add `context_window` to `LlmConfig` (`src/config.rs`) and track current prompt token usage in `Session`.
- [x] **Summarization State Machine (`src/agent/compact.rs`):**
  - [x] Trigger compaction automatically when `current_tokens >= context_window * 0.85`, or manually via `/compact` in the TUI. Keep `Session::fit_history` as a hard byte-budget safety net.
  - [x] Partition `Session::history` into `[system_prompt]`, `[older_messages_to_compact]`, and `[preserved_recent_turns]` (retaining the last ~15–20% of tokens verbatim without ever splitting tool-call / tool-result pairs).
  - [x] Call the configured `LlmProvider` with a structured 5-part handoff prompt:
    1. Primary Goal
    2. Technical Constraints
    3. Completed Changes & Files Modified
    4. Current State / Failing Tests
    5. Immediate Next Step
  - [x] Replace `[older_messages_to_compact]` in active memory with a `<compacted_history>` message while keeping the on-disk `.jsonl` log untouched.

### Phase 4: TUI Polish, Diffs & Slash Commands (~2–4 days)
- [x] **Unified Diff Previews:**
  - [x] Add `similar` to `Cargo.toml` and generate unified diffs in `src/tools/editor.rs` for `str_replace` / `insert` (for both transcript display and out-of-workspace approval prompts).
  - [x] Render green/red line-numbered diffs in `src/tui/ui.rs`.
- [x] **Rich Transcript & Input:**
  - [x] Render assistant Markdown blocks with `pulldown-cmark` (and optional `syntect` code highlighting).
  - [x] Replace the single-line input buffer in `src/tui/app.rs` / `ui.rs` with `tui-textarea` supporting `Enter` to submit and `Shift+Enter` / `Alt+Enter` for newlines.
  - [x] Add mouse wheel scrolling (`EnableMouseCapture` + `MouseEventKind::ScrollUp`/`ScrollDown`) and an auto-follow indicator when scrolled up.
- [x] **Approval Modal & Slash Commands:**
  - [x] Upgrade the footer approval prompt to a modal/panel showing the exact command or out-of-workspace path with `[y] Allow once  [a] Allow for session  [n] Deny`.
  - [x] Implement `/compact`, `/model <name>`, `/sandbox <mode>`, and `/quit` alongside the existing `/clear`.

### Phase 5: Cross-Platform Targets & Hardening Verification (~1 day)
- [x] **Linux ARM64 Target:**
  - [x] Add `aarch64-unknown-linux-gnu` (or `aarch64-unknown-linux-musl`) build alias to `.cargo/config.toml` and job to `.github/workflows/release.yml`.
- [x] **Privacy & Sandbox Verification:**
  - [x] Verify zero unexpected outbound sockets at startup and idle (`lsof -i` / `ss -tupn`).
  - [x] Add Unix integration tests confirming `curl https://example.com` and `cat ~/.ssh/id_rsa` fail with network/permission errors under default `workspace-write` sandbox policy.
  - [x] Add an end-to-end compaction test simulating a multi-turn session exceeding 85% of a small `context_window` (e.g., 16k).