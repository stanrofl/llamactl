# Cypher

`cypher` is a terminal-based coding agent written in Rust. It connects to any OpenAI-compatible Chat Completions streaming API (such as `llama-server`, `splash`, or hosted endpoints), runs an interactive Ratatui TUI or headless CLI mode, and equips the model with a workspace-confined file editor, file search tools (`glob`/`grep`), and a persistent, OS-sandboxed shell.

## Quickstart

Requires stable Rust (`edition = "2021"`), `bash` (Unix) or PowerShell 7 `pwsh` (Windows), an OpenAI-compatible `/v1/chat/completions` streaming endpoint, and a model specified via `--model`, `CYPHER_MODEL`, or `cypher.toml` (see [Building & Compiling](./docs/build.md) and [Configuration & CLI](./docs/configuration.md)).

1. **Build or install `cypher`:**

   ```sh
   cargo build --release
   # Or install directly into ~/.cargo/bin:
   cargo install --path .
   ```

2. **Run interactively or headlessly:**

   ```sh
   # Interactive TUI (agent/coding mode)
   cypher --model qwen2.5-coder:32b --base-url http://localhost:11434/v1

   # Headless single-task run
   cypher --model gpt-4o --base-url https://api.openai.com/v1 "Fix the failing unit tests in src/"
   ```

   If you are using `llamactl`, you can also launch `cypher` directly against a managed server with `llamactl cypher` (see [Usage & Options](../docs/usage.md)).

In the TUI, your prompts appear in right-aligned boxes. Cypher's replies start at the left edge, with tool calls indented underneath. Switch color themes at launch with `--theme` (or `CYPHER_THEME` / `[ui] theme` in `cypher.toml`), or run `/theme` for an interactive picker with live preview (`default`, `dark`, `light`, `high-contrast`; non-empty `NO_COLOR` defaults to `high-contrast`).

Drag to copy transcript text, click `[Copy]` on a code block, or press `F2` to use native terminal selection. `/copy` copies the full last reply and `/copy code` copies its last fenced code block.

Scroll up to read earlier output without following incoming text. A scrollbar shows your position in longer transcripts. The footer shows new lines; `End` returns to live output.

Use `Ctrl+F` to search messages, commands, and tool output. `Up` and `Down` navigate matches; `Esc` returns to your draft.

Draft the next prompt while Cypher works and press `Enter` once it's idle. `Esc` dismisses completions before clearing the prompt; `Ctrl+C` cancels an active turn without discarding your draft.

Files added with `/attach` stay listed above the prompt until you send. Use `/attach` without a path to see the full list. `/edit` restores your original text and explicit attachments, refreshing `@file` mentions on send. `/retry` reuses the original file snapshots.

Click a tool heading to toggle its output, or press `F3` and use `Up` / `Down` and `Enter`. `Esc` returns to the prompt. `Ctrl+O` toggles all tools together.

In approval dialogs, use the arrow keys, mouse wheel, or `PgUp` / `PgDn` to review long commands and diffs before deciding.

## Documentation

- [Building & Compiling](./docs/build.md) — Requirements, Cargo builds, test/lint checks, and cross-compilation aliases
- [Configuration & CLI](./docs/configuration.md) — Precedence order, `cypher.toml`, `CYPHER_*` environment variables, and CLI options
- [Usage](./docs/usage.md) — Keybindings, slash commands, approval prompts, built-in tools, OS sandboxing, and session persistence/compaction
