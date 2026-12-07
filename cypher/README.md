# Cypher

`cypher` is a terminal-based coding agent written in Rust. It connects to any OpenAI-compatible Chat Completions streaming API, runs an interactive Ratatui TUI or headless CLI mode, and equips the model with a workspace-confined file editor and a persistent, OS-sandboxed shell.

## Requirements

- **Rust toolchain:** Stable Rust (`edition = "2021"`) via [rustup](https://rustup.rs/)
- **Shell runtime:**
  - **macOS / Linux:** `bash` (macOS uses `/usr/bin/sandbox-exec`; Linux uses kernel Landlock + seccomp)
  - **Windows:** PowerShell 7 (`pwsh`) on `PATH` (OS-level shell sandboxing is not supported on Windows)
- **LLM endpoint:** Any OpenAI-compatible `/v1/chat/completions` streaming endpoint (for example, a local `llama.cpp`, vLLM, Ollama, or hosted API)

## Building & Compiling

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

### Running Checks & Tests

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

### Cross-Compilation Aliases

[`.cargo/config.toml`](./.cargo/config.toml) defines release build aliases matching the CI release workflow:

| Alias | Target | Tooling |
| --- | --- | --- |
| `cargo build-linux` | `x86_64-unknown-linux-musl` | `cargo-zigbuild` + Zig |
| `cargo build-linux-arm64` | `aarch64-unknown-linux-musl` | `cargo-zigbuild` + Zig |
| `cargo build-macos` | `aarch64-apple-darwin` | `cargo-zigbuild` + Zig |
| `cargo build-windows` | `x86_64-pc-windows-msvc` | `cargo-xwin` + LLVM/Clang |

## Configuration

`cypher` resolves settings in the following precedence order (highest to lowest):

1. CLI flags
2. Environment variables (`CYPHER_*`)
3. TOML configuration file
4. Built-in defaults

`llm.model` is required (either in the config file, via `CYPHER_MODEL`, or with `--model`).

### Config File Locations

If `--config <PATH>` is not passed, `cypher` checks:

1. `config.toml` next to the `cypher` executable
2. User config directory:
   - **macOS / Linux:** `$XDG_CONFIG_HOME/cypher/cypher.toml` or `~/.config/cypher/cypher.toml`
   - **Windows:** `%APPDATA%\cypher\cypher.toml`

`cypher` never loads `./cypher.toml` from the current workspace implicitly.

### Example `cypher.toml`

Unknown fields are rejected. Below are all supported keys and their defaults (except `model`, which has no default):

```toml
[llm]
base_url = "http://localhost:8080/v1"
model = "your-model-name"
# api_key = ""             # Prefer CYPHER_API_KEY; blank values are ignored
idle_timeout = 600         # Stream idle timeout in seconds
context_window = 128000    # Token budget used for automatic context compaction

[agent]
mode = "agent"            # "agent" (coding + tools) or "chat" (tool-free chat/writing)
system_prompt = "You are a coding assistant."
max_iterations = 100
max_history_bytes = 98304  # 96 KiB hard history budget
confirm_commands = false   # Prompt before every shell command

[workspace]
root = "."
command_timeout = 120      # Default shell command timeout in seconds
max_command_timeout = 600  # Maximum per-command timeout the model may request
max_tool_output_bytes = 16384
sandbox_mode = "workspace-write" # "read-only", "workspace-write", or "off"

# Optional custom presets (also includes built-ins: coding, writing, concise)
# [presets.prose]
# mode = "chat"
# system_prompt = "You are a creative writing partner."
```

> **Note:** `llm.base_url` must be an `http://` or `https://` URL with no embedded credentials, query string, or fragment. `cypher` appends `/chat/completions` automatically.

### Environment Variables

| Variable | Overrides |
| --- | --- |
| `CYPHER_BASE_URL` | `llm.base_url` |
| `CYPHER_MODEL` | `llm.model` |
| `CYPHER_CONTEXT_WINDOW` | `llm.context_window` |
| `CYPHER_API_KEY` | `llm.api_key` (automatically stripped from child shell environments) |
| `CYPHER_MODE` | `agent.mode` (`agent` or `chat`) |
| `CYPHER_ROOT` | `workspace.root` |
| `CYPHER_SANDBOX_MODE` | `workspace.sandbox_mode` (`read-only`, `workspace-write`, `off`) |

## Usage

Run without a task to start the interactive TUI, or pass a task string to run headlessly:

```sh
# Interactive TUI (agent/coding mode)
cypher --model qwen2.5-coder:32b --base-url http://localhost:11434/v1

# Interactive TUI (chat/writing mode)
cypher --mode chat --preset writing --model gemma-4 --base-url http://localhost:8888/v1

# Headless single-task run
cypher --model gpt-4o --base-url https://api.openai.com/v1 "Fix the failing unit tests in src/"
```

### CLI Options

```text
Usage: cypher [OPTIONS] [TASK]

Options:
  --config <PATH>             Configuration file
  --base-url <URL>            Chat Completions base URL
  --model <MODEL>             Model name
  --context-window <TOKENS>   Context window token budget for compaction
  --mode <MODE>               Harness mode: agent (default) or chat
  --preset <NAME>             System prompt / mode preset from config or built-ins
  --root <PATH>               Workspace root
  --system-prompt <TEXT>      System prompt
  --max-iterations <COUNT>    Maximum LLM requests
  --command-timeout <SECONDS> Command timeout
  --sandbox <MODE>            Sandbox mode: read-only, workspace-write, off
  --resume [PATH|ID]          Resume a saved session (defaults to latest)
  --list-sessions             List saved sessions and exit
  --confirm                   Ask before each shell command
  -h, --help                  Show this help
```

Use `--` before a task that begins with `-`. In headless mode, `--confirm` requires an interactive stdin terminal.

## Interactive TUI

### Keybindings

| Key | Action |
| --- | --- |
| `Enter` | Submit prompt or slash command |
| `Shift+Enter` / `Alt+Enter` | Insert newline in prompt |
| `Tab` | Accept top `/command` or `@file` completion |
| `Up` / `Down` | Navigate input history (at top/bottom of input) |
| `Ctrl+T` | Toggle collapsed thinking blocks |
| `Ctrl+O` | Toggle collapsed tool stdout/stderr output |
| `Ctrl+U` | Clear the input box |
| `PgUp` / `PgDn` / Mouse Wheel | Scroll transcript |
| `End` | Jump back to bottom and resume auto-follow |
| `Ctrl+C` | Cancel active turn, or quit when idle |
| `Esc` | Quit when idle (or deny when an approval modal is open) |

### Slash Commands

| Command | Description |
| --- | --- |
| `/help` | Show available commands and shortcuts |
| `/mode [agent\|chat]` | Show or switch harness mode (`agent` enables tools/shell; `chat` is tool-free) |
| `/preset [NAME]` | List presets or apply a named mode/system-prompt preset |
| `/system [TEXT]` | Show or update the active system prompt |
| `/retry` | Regenerate the last assistant response |
| `/edit` | Pull the last user prompt back into the input box for editing |
| `/undo` | Remove the last user turn from conversation history |
| `/attach <PATH>` | Attach a UTF-8 workspace file (up to 64 KiB) to your next message |
| `/export <PATH>` | Export the conversation to a new Markdown file in the workspace |
| `/copy [code]` | Copy the last assistant message (or last fenced code block) to clipboard |
| `/thinking` | Toggle collapsed thinking blocks (`Ctrl+T`) |
| `/mouse` | Toggle terminal mouse capture for native text selection |
| `/sessions` | List recent saved sessions |
| `/resume [ID\|latest]` | Resume a saved session without restarting |
| `/compact` | Summarize older turns in memory using the configured model |
| `/model [NAME]` | Show the active model or switch to `NAME` |
| `/sandbox [MODE]` | Show the active sandbox mode or switch (`read-only`, `workspace-write`, `off`) |
| `/clear` | Clear in-memory conversation history and start a fresh session log |
| `/quit` | Exit the TUI |

### Approval Prompts

When confirmation is enabled (`--confirm`), a sandboxed command hits a permission/network block, or the editor is asked to access a file outside the workspace root, `cypher` opens an approval prompt with three choices:

- `[y]` Allow once
- `[a]` Allow for the rest of the session (tracked by command/path pattern)
- `[n]` or `Esc` Deny

## Built-in Tools & Sandboxing

In `agent` mode (the default), the model has four built-in tools (in `chat` mode, no tools are registered or prewarmed):

- **Editor (`str_replace_editor`):** `view` (line-numbered), `create`, `str_replace`, and `insert` with atomic file writes and unified diff previews. Access is confined to `--root` unless approved.
- **Shell (`bash` / `pwsh`):** Persistent `bash` (Unix) or `pwsh` (Windows) session with streaming output, timeouts, and output truncation (`max_tool_output_bytes`).
- **Glob (`glob`):** Workspace-confined recursive file finder supporting `*`, `**`, and `?`.
- **Grep (`grep`):** Workspace-confined UTF-8 text search supporting literal text, `|`, `^`, `$`, `.*`, glob filters, and case-insensitive matching.

### Sandbox Modes

- `workspace-write` *(default)*: Allows writes inside the workspace root and `/tmp`, blocks network access, and permits read access to system/toolchain paths and the workspace.
- `read-only`: Denies writes and network access.
- `off`: Disables OS-level sandboxing.

**Platform behavior:**
- **macOS:** Enforced with `/usr/bin/sandbox-exec` using a generated Seatbelt profile.
- **Linux:** Enforced with Landlock (`ABI::V5`) and seccomp network filtering.
- **Windows:** No OS-level sandboxing is applied; shell commands run directly (use `--confirm` if interactive approval is needed).

## Session Persistence & Context Compaction

- **Session logs:** Conversations are persisted as append-only JSONL files (mode `0600` on Unix) in:
  - **macOS / Linux:** `$XDG_DATA_HOME/cypher/sessions` or `~/.local/share/cypher/sessions`
  - **Windows:** `%LOCALAPPDATA%\cypher\sessions` (or `%APPDATA%\cypher\sessions`)
- **Listing & resuming:** Run `cypher --list-sessions` to inspect saved sessions, `cypher --resume` to resume the latest session, or `cypher --resume <ID|PATH>` to resume a specific session by full path, filename, ID, or unique ID prefix.
- **Compaction:** When token usage reaches 85% of `llm.context_window` (or when you run `/compact`), `cypher` summarizes older turns in memory into a structured handoff while keeping recent turns verbatim and leaving the on-disk `.jsonl` log uncompacted.
