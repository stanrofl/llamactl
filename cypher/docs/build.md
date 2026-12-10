# Building & Compiling

## Requirements

- **Rust toolchain:** Stable Rust (`edition = "2021"`) via [rustup](https://rustup.rs/)
- **Shell runtime:**
  - **macOS / Linux:** `bash` (macOS uses `/usr/bin/sandbox-exec`; Linux uses kernel Landlock + seccomp)
  - **Windows:** PowerShell 7 (`pwsh`) on `PATH` (OS-level shell sandboxing is not supported on Windows)
- **LLM endpoint:** Any OpenAI-compatible `/v1/chat/completions` streaming endpoint (for example, a local `llama.cpp`, vLLM, Ollama, or hosted API)

## Cargo Builds & Installation

From the `cypher/` directory:

Build a debug binary:

```sh
cargo build
```

Build an optimized release binary (outputs to `target/release/cypher` or `target/release/cypher.exe`):

```sh
cargo build --release
```

Or install `cypher` directly into your Cargo bin directory (`~/.cargo/bin`):

```sh
cargo install --path .
```

To build both `llamactl` and release `cypher` together from the repository root, see the root [Build & Install](../../docs/build-and-install.md) guide.

## Running Checks & Tests

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Cross-Compilation Aliases

[`.cargo/config.toml`](../.cargo/config.toml) defines release build aliases matching the CI release workflow:

| Alias | Target | Tooling |
| --- | --- | --- |
| `cargo build-linux` | `x86_64-unknown-linux-musl` | `cargo-zigbuild` + Zig |
| `cargo build-linux-arm64` | `aarch64-unknown-linux-musl` | `cargo-zigbuild` + Zig |
| `cargo build-macos` | `aarch64-apple-darwin` | `cargo-zigbuild` + Zig |
| `cargo build-windows` | `x86_64-pc-windows-msvc` | `cargo-xwin` + LLVM/Clang |

---

See also: [Cypher README](../README.md) · [Configuration & CLI](./configuration.md) · [TUI, Tools & Sessions](./tui-and-tools.md)
