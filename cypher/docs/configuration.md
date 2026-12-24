# Configuration & CLI

## Precedence

`cypher` resolves settings in the following precedence order (highest to lowest):

1. CLI flags
2. Environment variables (`CYPHER_*`)
3. TOML configuration file
4. Built-in defaults

`llm.model` is required (either in the config file, via `CYPHER_MODEL`, or with `--model`).

## Config File Locations

If `--config <PATH>` is not passed, `cypher` checks:

1. `config.toml` next to the `cypher` executable
2. User config directory:
   - **macOS / Linux:** `$XDG_CONFIG_HOME/cypher/cypher.toml` or `~/.config/cypher/cypher.toml`
   - **Windows:** `%APPDATA%\cypher\cypher.toml`

`cypher` never loads `./cypher.toml` from the current workspace implicitly. In `agent` mode, it automatically injects an `<environment_context>` block and discovers `AGENTS.override.md` / `AGENTS.md` instruction files (from `$XDG_CONFIG_HOME/cypher/AGENTS.md` or `~/.config/cypher/AGENTS.md` on macOS/Linux, or `%APPDATA%\cypher\AGENTS.md` on Windows, and along the path from the Git root down to `--root`, capped at 32 KiB).

## Example `cypher.toml`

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
# max_history_bytes = 98304 # Optional hard byte cap; by default llm.context_window compaction governs history
confirm_commands = false   # Prompt before every shell command

[workspace]
root = "."
command_timeout = 120      # Default shell command timeout in seconds
max_command_timeout = 600  # Maximum per-command timeout the model may request
max_tool_output_bytes = 16384
sandbox_mode = "workspace-write" # "read-only", "workspace-write", or "off"

[ui]
theme = "default"          # "default", "dark", "light", or "high-contrast"

# Optional custom presets (also includes built-ins: coding, writing, concise)
# [presets.prose]
# mode = "chat"
# system_prompt = "You are a creative writing partner."
```

> **Note:** `llm.base_url` must be an `http://` or `https://` URL with no embedded credentials, query string, or fragment. `cypher` appends `/chat/completions` automatically.

## Environment Variables

| Variable | Overrides |
| --- | --- |
| `CYPHER_BASE_URL` | `llm.base_url` |
| `CYPHER_MODEL` | `llm.model` |
| `CYPHER_CONTEXT_WINDOW` | `llm.context_window` |
| `CYPHER_API_KEY` | `llm.api_key` (automatically stripped from child shell environments) |
| `CYPHER_MODE` | `agent.mode` (`agent` or `chat`) |
| `CYPHER_ROOT` | `workspace.root` |
| `CYPHER_SANDBOX_MODE` | `workspace.sandbox_mode` (`read-only`, `workspace-write`, `off`) |
| `CYPHER_THEME` | `ui.theme` (`default`, `dark`, `light`, `high-contrast`) |
| `NO_COLOR` | Defaults `ui.theme` to `high-contrast` when non-empty and no higher-precedence theme is set |

## Usage & CLI Options

Run without a task to start the interactive TUI, or pass a task string to run headlessly:

```sh
# Interactive TUI (agent/coding mode)
cypher --model qwen2.5-coder:32b --base-url http://localhost:11434/v1

# Interactive TUI (chat/writing mode)
cypher --mode chat --preset writing --model gemma-4 --base-url http://localhost:8888/v1

# Headless single-task run
cypher --model gpt-4o --base-url https://api.openai.com/v1 "Fix the failing unit tests in src/"
```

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
  --theme <NAME>              Color theme: default, dark, light, high-contrast
  --resume [PATH|NAME]        Resume a saved session (defaults to latest)
  --list-sessions             List saved sessions and exit
  --confirm                   Ask before each shell command
  -h, --help                  Show this help
```

Use `--` before a task that begins with `-`. In headless mode, `--confirm` requires an interactive stdin terminal.

---

See also: [Cypher README](../README.md) · [Building & Compiling](./build.md) · [Usage](./usage.md)
