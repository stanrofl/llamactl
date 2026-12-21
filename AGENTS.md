# AGENTS.md

## Repository Overview

This monorepo contains two components:

- **`llamactl` (root, Go 1.21+)**: CLI orchestrator (`cmd/llamactl/main.go`, `internal/llamacpp/`, `internal/splash/`, `internal/server/`) for installing/updating/running `llama.cpp` (`llama-server`) and `splash`, managing port-scoped background instances (`~/.llamactl/llama-server-<port>.json`), and launching `cypher`.
- **`cypher/` (Rust, edition 2021)**: Standalone OpenAI-compatible terminal coding agent (`cypher/src/agent/`, `llm/`, `tools/`, `tui/`, `cli.rs`, `config.rs`, `context.rs`, `workspace.rs`) with an interactive Ratatui TUI, headless CLI mode, workspace-confined file editor, and OS-sandboxed shell.

## Integration Boundary (Go <-> Rust)

- `internal/server/cypher.go` (`RunCypher`, `buildCypherArgs`, `findCypherBinary`) is the integration seam between `llamactl` and `cypher`.
- `llamactl` invokes `cypher` as a subprocess, passing `--base-url`, `--model`, `--context-window`, `--mode chat` (for chat-mode profiles when not overridden), and any user pass-through args.
- **Contract guardrail**: Any changes to CLI flags, flag names, or `CYPHER_*` config precedence in `cypher/src/cli.rs` or `cypher/src/config.rs` must be checked against `internal/server/cypher.go` and `internal/server/cypher_test.go` (and vice versa).
- **Binary resolution gotcha**: `findCypherBinary` checks (1) a sibling binary next to `llamactl`, (2) `<exe-dir>/cypher/target/release/cypher`, (3) `PATH`, and (4) cwd `cypher/target/release/cypher` (it does **not** use `cypher/target/debug/cypher`). Build with `./build.sh` (or `cargo build --release --locked --manifest-path cypher/Cargo.toml`) when testing `llamactl cypher` end-to-end.

## Build, Lint & Test

Run only the checks relevant to the components you changed (or both when touching the integration seam):

### Go (`llamactl`)
- Unit tests: `go test ./...` (or targeted, e.g. `go test ./internal/server/...`)
- Static analysis: `go vet ./...`
- Cross-OS check when editing `internal/server/instance/`:
  - `GOOS=linux go vet ./...`
  - `GOOS=windows go vet ./...`
- Build: `./build.sh` (or `.\build.ps1` on Windows; both compile `llamactl` and release `cypher` together; `--release` installs both to `$HOME/bin` on Unix and `-Release` installs both to `%LOCALAPPDATA%\Programs\llamactl` on Windows)

### Rust (`cypher`)
Always pass `--manifest-path cypher/Cargo.toml` when running Cargo from the repo root:
- Format check: `cargo fmt --manifest-path cypher/Cargo.toml --check`
- Lint: `cargo clippy --manifest-path cypher/Cargo.toml --all-targets -- -D warnings`
- Tests: `cargo test --manifest-path cypher/Cargo.toml`

## Conventions & Guardrails

- **Unit tests vs. live verification**:
  - Keep automated unit tests (`go test`, `cargo test`) fast, deterministic, and isolated: use dependency injection (`cypherRunnerDeps` in `internal/server/cypher.go`, `cypher/src/test_support.rs`), temporary directories, and local loopback mocks rather than requiring external networks, real model weights, or mutating `~/.llamactl/`.
  - For live end-to-end verification, spinning up real `llamactl`/`cypher` instances is encouraged—just use a non-default `--port` to avoid colliding with existing instances (e.g., port `8888`) and clean up spawned servers afterward (`--ephemeral` or `llamactl stop --port <port>`).
- **Platform-specific code**: Preserve OS-specific implementations and build tags:
  - Go: `*_darwin.go`, `*_linux.go`, `*_unix.go`, `*_windows.go` in `internal/server/instance/`.
  - Rust: `target_os = "macos"` (`sandbox-exec`), `target_os = "linux"` (`landlock` + `seccompiler`), and `cfg(windows)` (`windows-sys` JobObjects) in `cypher/src/tools/shell/`.
- **Minimal dependencies (Go & Rust)**: Keep both `go.mod` and `cypher/Cargo.toml` dependencies at a minimum. Prefer the standard library; add an external dependency only when the standard library is severely lacking.
- **Cypher configuration invariants**: Config precedence is `CLI flags > CYPHER_* env vars > TOML config > defaults`. Unknown TOML fields must be rejected, and `cypher` must never implicitly load `./cypher.toml` from the current workspace.
- **Documentation sync**: Update `README.md` and `docs/` (`docs/build.md`, `docs/usage.md`) for `llamactl` CLI, profile, or build-script changes, and update `cypher/README.md` and `cypher/docs/` (`cypher/docs/build.md`, `cypher/docs/configuration.md`, `cypher/docs/usage.md`) for `cypher` CLI flags, `CYPHER_*` env vars, `cypher.toml` schema, or TUI/tool changes.
