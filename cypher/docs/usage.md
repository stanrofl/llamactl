# Usage

## Interactive TUI

Sent prompts sit in right-aligned boxes, with the text inside aligned left to preserve indentation. Boxes fit the prompt up to 80% of the transcript width and can use the full width in narrow terminals. Replies use the left edge. `Ctrl+F` and Cypher's drag-to-copy use the prompt text without borders, alignment padding, or extra line breaks from wrapping.

When the transcript is empty (on launch or after `/clear`), Cypher shows the active workspace path (in agent mode) and recent sessions (named saves plus the rolling unsaved `latest` recovery session) so you can quickly `/resume`.

### Keybindings

| Key | Action |
| --- | --- |
| `Enter` | Submit a prompt or slash command when idle |
| `Shift+Enter` / `Alt+Enter` / `Ctrl+Enter` / `Ctrl+J` / `\`+`Enter` | Insert newline in prompt (`Ctrl+J` and `\`+`Enter` work in terminals without `Shift+Enter` disambiguation) |
| `Tab` | Accept selected `/command` or `@file` completion |
| `Up` / `Down` | Scroll through all matching completions (when popup open), move across wrapped prompt lines, or navigate input history |
| `Ctrl+T` | Toggle collapsed thinking blocks |
| `Ctrl+F` | Search the transcript; `Enter` / `Down` next, `Shift+Enter` / `Up` previous, `Esc` close |
| `F3` | Browse individual tools: `Up` / `Down` select, `Enter` / `Space` toggle, `Esc` / `F3` return to input |
| `Ctrl+O` | Toggle all tool sections together, replacing individual choices |
| `Ctrl+U` | Clear the input box |
| `PgUp` / `PgDn` / Mouse Wheel | Scroll by one visible transcript page / three lines with the wheel |
| Left drag / `[Copy]` | Copy visible transcript text on release / copy a code block without its borders |
| `F2` | Toggle between Cypher mouse controls and native terminal selection, even while generating |
| `End` | Jump back to bottom and resume auto-follow |
| `Ctrl+C` | Cancel the active turn, keeping the draft. When idle, clear input first; quit if empty |
| `Esc` | Deny a pending approval, dismiss completions, or clear the draft, in that order. Quit only when idle with empty input |

You can type, paste, edit, and complete a draft while Cypher works. `Enter` during a turn keeps the draft without queuing it. Press `Enter` when idle to send. After dismissing completions, edit the prompt or press `Tab` to reopen them.

`Ctrl+F` searches the retained transcript, including commands, errors, and folded tool output, without changing the draft. Type or paste a literal query; ASCII letters match regardless of case. Search starts at the newest match, highlights it, and wraps in either direction. Matching tool output is temporarily revealed. `Ctrl+U` clears the query. Expand thinking with `Ctrl+T` before searching if you want to include it.

Drag across the transcript to copy what you see. The view stays still until you release the mouse. To use your terminal's own selection and copy shortcut instead, press `F2` (or run `/mouse` when idle). Use `PgUp` and `PgDn` while mouse capture is off; press `F2` again to restore wheel scrolling.

When the transcript overflows, the scrollbar on the right shows your position and the fraction of wrapped output in view. Scrolling up pins the first visible transcript row as the reply grows. The footer counts new display lines below you. Press `End` or scroll back to the bottom to follow live output again.

Click a tool heading (`▸` / `▾`) or its compact output summary to toggle just that call's results, stdout, stderr, and diff. Dragging still copies text. `F3` works even with native selection enabled and keeps your draft intact. Expanding a section shows the output retained in the transcript; clipped text cannot be recovered by expanding.

Run `/theme` (with no argument) to open an interactive theme picker with live preview: use `Up` / `Down` to preview themes immediately, `Enter` (or `Space`) to apply, and `Esc` to cancel and revert. Browsing `/theme ` completions also previews each highlighted theme live, and `Enter` applies it directly.

### Slash Commands

| Command | Description |
| --- | --- |
| `/help` | Show available commands and shortcuts |
| `/mode [agent\|chat]` | Show or switch harness mode (`agent` enables tools/shell; `chat` is tool-free) |
| `/preset [NAME]` | List presets or apply a named mode/system-prompt preset |
| `/system [TEXT]` | Show or update the active system prompt |
| `/retry` | Regenerate the last response using the original file snapshots |
| `/edit` | Restore the text you typed and any explicit attachments. Resolve `@file` mentions again when you send |
| `/undo` | Remove the last user turn from conversation history |
| `/attach [PATH]` | Attach a UTF-8 workspace file (up to 64 KiB) to your next message, or list all pending paths with no argument |
| `/export <PATH>` | Export the conversation to a new Markdown file in the workspace |
| `/copy [code]` | Copy the last assistant message (or last fenced code block) to clipboard |
| `/thinking` | Toggle collapsed thinking blocks (`Ctrl+T`) |
| `/mouse` | Toggle terminal mouse capture for native text selection |
| `/save [--force] <NAME>` | Save the current session under a memorable name and bind future turns to it |
| `/sessions` | List recent saved sessions (and rolling `latest` if present) |
| `/resume [NAME\|latest]` | Resume a saved session (or `latest`) without restarting |
| `/compact` | Summarize older turns in memory using the configured model |
| `/model [NAME]` | Show the active model or switch to `NAME` |
| `/sandbox [MODE]` | Show the active sandbox mode or switch (`read-only`, `workspace-write`, `off`) |
| `/theme [NAME]` | Open the interactive theme picker with live preview, or switch directly (`default`, `dark`, `light`, `high-contrast`) |
| `/clear` | Clear in-memory conversation history and start a fresh turn |
| `/quit` | Exit the TUI |

The count and names of pending attachments stay above the prompt as you type or scroll. If the list is shortened, run `/attach` to see all paths. Sending consumes the pending files. `/edit` restores the edited prompt's attachments; `/clear` and successful `/resume` discard pending attachments.

In agent mode, an `@file` mention adds the current workspace file to the model request. Repeated mentions of the same file are included once. An explicit `/attach` snapshot takes precedence over a mention of that file. Session logs store these file snapshots separately from your prompt, so resuming and retrying keep the original context. The transcript, session preview, and Markdown export show your original prompt without injected file contents.

### Approval Prompts

When confirmation is enabled (`--confirm`), a sandboxed command hits a permission/network block, or the editor is asked to write in `read-only` sandbox mode, modify `.git/`, or access a file outside the workspace root, `cypher` opens an approval prompt with three choices:

- `[y]` Allow once
- `[a]` Allow for the rest of the session (tracked by subcommand-scoped command pattern—or exact command for pipelines/wrappers—or by file path)
- `[n]` or `Esc` Deny

Long commands and diffs scroll inside the dialog without moving the transcript. Use `Up` / `Down` or the mouse wheel to scroll, `PgUp` / `PgDn` to move a page, and `Home` / `End` to jump to the first or last row. The bottom border shows the visible row range when content overflows, and all three choices stay visible.

## Built-in Tools & Sandboxing

In `agent` mode (the default), `cypher` injects `<environment_context>` plus any discovered `AGENTS.override.md` / `AGENTS.md` instructions into the model request and gives the model four built-in tools (in `chat` mode, no tools or workspace instructions are injected or prewarmed):

- **Editor (`str_replace_editor`):** `view` (line-numbered), `create`, `str_replace`, and `insert` with atomic file writes and unified diff previews. Access is confined to `--root`; writes in `read-only` sandbox mode or inside `.git/` require approval (and are declined in headless non-interactive mode) unless already escalated.
- **Shell (`bash` / `pwsh`):** Persistent `bash` (Unix) or `pwsh` (Windows) session with streaming output, timeouts, and output truncation (`max_tool_output_bytes`).
- **Glob (`glob`):** Workspace-confined recursive file finder supporting `*`, `**`, and `?` while respecting `.gitignore` and `.git/info/exclude`.
- **Grep (`grep`):** Workspace-confined UTF-8 text search supporting literal text, `|`, `^`, `$`, `.*`, glob filters, and case-insensitive matching while respecting `.gitignore` and `.git/info/exclude`.

### Sandbox Modes

- `workspace-write` *(default)*: Allows writes inside the workspace root and `/tmp`, blocks network access, and permits read access to system/toolchain paths and the workspace.
- `read-only`: Denies writes (editor writes require explicit approval and are declined in non-interactive mode) and network access.
- `off`: Disables OS-level sandboxing.

**Platform behavior:**

- **macOS:** Enforced with `/usr/bin/sandbox-exec` using a generated Seatbelt profile (including read-only protection for `.git/` in `workspace-write` mode).
- **Linux:** Enforced with Landlock (`ABI::V6`) and seccomp network filtering (fails closed if Landlock is unsupported by the kernel—pass `--sandbox off` to opt out; `.git/` write protection is enforced at the `str_replace_editor` approval layer).
- **Windows:** No OS-level sandboxing is applied; shell commands run directly (use `--confirm` if interactive approval is needed).

## Session Persistence & Context Compaction

- **Rolling `latest` & manual saves:** Unsaved sessions do not create timestamped files. Once a turn begins, an unsaved session writes to a single rolling `latest.jsonl` recovery file (mode `0600` on Unix) in:
  - **macOS / Linux:** `$XDG_DATA_HOME/cypher/sessions` or `~/.local/share/cypher/sessions`
  - **Windows:** `%LOCALAPPDATA%\cypher\sessions` (or `%APPDATA%\cypher\sessions`)
  Run `/save <name>` (or `/save --force <name>` to overwrite a different existing save) to promote the conversation to `<name>.jsonl` and bind future turns to it; promoting from `latest.jsonl` removes the rolling file so it is not duplicated. Saving from an already-named session to a new name keeps the original file intact. Running `/clear` detaches the live session without deleting `latest.jsonl`, so `/resume latest` can still recover it until a new prompt overwrites `latest.jsonl`.
- **Persistence failures & header badge:** Named sessions show `session <name>` in the TUI header, while unsaved sessions show no session label. If session storage is unavailable or a write fails, `cypher` surfaces a warning (`[warning]` on `stderr` in headless mode; a yellow transcript warning and `[not saved]` header badge in the TUI) while continuing the conversation in memory.
- **Listing & resuming:** Run `cypher --list-sessions` (or `/sessions` in the TUI) to inspect saved sessions and rolling `latest (unsaved)`. Run `cypher --resume` (or `/resume`) to resume the most recently modified session, `cypher --resume latest` (or `/resume latest`) to prefer the rolling `latest.jsonl` recovery file, or `cypher --resume <NAME|PATH>` to resume a specific session by full path, filename, name, or unique prefix. In the TUI, type `/resume ` and use `Up`/`Down` with `Enter` to open a saved session (or `Tab` to complete its name).
- **Compaction:** When token usage reaches 85% of `llm.context_window` (or when you run `/compact`), `cypher` summarizes older turns in memory into a structured handoff while keeping recent turns verbatim and leaving the on-disk `.jsonl` log uncompacted.
- **Incomplete summaries:** Only a nonempty summary that finishes normally can replace history. A truncated stream or unexpected tool call produces a status notice during automatic compaction or an error for `/compact`. Existing history budget limits still apply.

---

See also: [Cypher README](../README.md) · [Building & Compiling](./build.md) · [Configuration & CLI](./configuration.md)
