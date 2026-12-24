# Usage & Options

```sh
llamactl <profile> [options]
llamactl --model <org/model[:quant]> [options]
llamactl cypher [<profile>] [options] [-- <cypher-args...>]
llamactl stop [--port <number>]
llamactl list
llamactl install [--engine <llama.cpp|splash|all>] [--backend <auto|metal|vulkan|cuda|cpu>]
llamactl update [--engine <llama.cpp|splash|all>] [--backend <auto|metal|vulkan|cuda|cpu>] [--commit <sha> | --build <number>]
llamactl help
llamactl version
```

Options can appear before or after the profile name, and `--flag=value` syntax is supported. A profile name cannot be combined with `--model`.

## Profiles

Pass a preset profile name to start an inference server with pre-configured model and sampling settings (profiles default to `llama.cpp`; profiles with Splash support use `splash` on Apple Silicon):

- `agentic` (uses `splash` on Apple Silicon, `llama.cpp` elsewhere)
- `thinking` (uses `splash` on Apple Silicon, `llama.cpp` elsewhere)
- `voice` (`llama.cpp`)
- `writing` (`llama.cpp`)

If options are provided without a profile name or `--model` (for example, `llamactl --port 9000`), `voice` is used by default. You can override a profile's engine with `--engine llama.cpp` or `--engine splash`.

## Options

| Option | Description |
| :--- | :--- |
| `--engine <name>` | Override the inference engine (`llama.cpp` or `splash`; `install`/`update` also accept `all`) |
| `--backend <name>` | `llama.cpp` build backend for `install`/`update` (`auto`, `metal`, `vulkan`, `cuda`, `cpu`; default: `auto` on `install`, preserved from `CMakeCache.txt` on `update`) |
| `--model <name>` | Hugging Face model (`org/repo` or `org/repo:quant`) using generic server defaults |
| `--port <number>` | Port to start or stop (default: `8888`, servers listen on `0.0.0.0`) |
| `--ctx <number>` | Override context size |
| `--temp <number>` | Override sampling temperature |
| `--template <path>` | Path to a custom Jinja chat template file |
| `--lora <path-or-repo>` | LoRA adapter to apply at runtime: local `.gguf` file for `llama.cpp`; local PEFT directory (containing `adapter_config.json`) or Hugging Face repo (`org/repo[:subpath]`) for `splash` |
| `--multimodal` | Enable multimodal projection (`mmproj` / vision is disabled by default) |
| `--disable-reasoning` | Disable model reasoning (`--reasoning off` / `--reasoning-effort none`) |
| `--ephemeral` | Stop the server started by this `llamactl cypher` command when it exits (verifies launch ownership so a replacement server is never stopped) |
| `--verbose` | Run in the foreground with console output instead of background mode (cannot be combined with `cypher`) |

## Examples

```sh
# Start the voice profile in the background (default port: 8888)
llamactl voice

# Start a specific profile on a custom port
llamactl writing --port 9000

# Both instances can run at the same time; stop only the one on port 9000
llamactl stop --port 9000

# Run in the foreground with console output
llamactl thinking --verbose

# Launch a custom Hugging Face model with generic server defaults
llamactl --model unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL --ctx 32768 --temp 0.7

# Apply a local GGUF LoRA adapter on llama.cpp
llamactl agentic --engine llama.cpp --lora ./abliteration-lora.gguf

# Apply a PEFT LoRA adapter (local directory or Hugging Face repo) on splash
llamactl agentic --engine splash --lora org/my-peft-lora

# Stop the background server on the default port (8888)
llamactl stop

# List tracked background servers
llamactl list

# Launch cypher (reuses a running server on --port or starts agentic; voice/writing launch in chat mode)
llamactl cypher

# Launch cypher with a writing profile (automatically uses --mode chat)
llamactl cypher writing

# Launch cypher with a custom port, ephemeral server, and pass-through cypher args
llamactl cypher --port 8889 --ephemeral -- --sandbox read-only "Fix failing unit tests"
```

For `cypher` CLI flags and configuration options, see [Cypher Configuration & CLI](../cypher/docs/configuration.md).

## Multiple Instances

Each background instance is managed by its port. Start multiple instances on different ports, subject to available GPU and system memory. Starting another managed instance on an occupied port fails without changing its state. All instances continue to listen on `0.0.0.0` for network-wide access.

Use `llamactl stop --port 9000` (or `llamactl --port 9000 stop`) to stop only that instance. Bare `llamactl stop` always targets port `8888`; it does not select an arbitrary instance or stop every instance. Only `--port` is accepted with `stop`.

Use `llamactl list` to show tracked background instances in port order, with their engine, model identifier, PID, and `ready`/`not ready`/`stopping`/`stale`/`unknown` status. `ready` means the engine's readiness endpoint (`/health` for `llama.cpp`, `/ready` for `splash`) returned HTTP 200; `not ready` means the process is running but still downloading or loading the model. For older live records without a stored model identifier, `list` queries the server endpoint when available. Legacy instances are marked as such. Corrupt state and process-inspection errors are displayed and cause the command to return an error rather than silently omit a record. Foreground instances started with `--verbose` remain terminal-managed and are not included in the list; they should be stopped from their terminal. Instances started outside `llamactl` are not listed.

Starting a background server waits until it reports ready, exits, or is interrupted (with no hard timeout cap so large model downloads can finish); interrupting leaves the detached server running in the background. `llamactl cypher` likewise waits for a `not ready` managed server to become ready before launching `cypher`, reuses its persisted configured context size when `--ctx` / `--context-window` is not overridden, and with `--ephemeral` verifies the original launch token before stopping the server on exit (or when interrupted during startup).

Background state is stored separately for each port:

- `~/.llamactl/llama-server-<port>.json`: process identity and lifecycle state.
- `~/.llamactl/state.lock`: shared metadata lock; do not delete this file while commands are running.

State changes are protected by a cross-process lock. New instances record their executable and process creation identity so stale PID files do not identify an unrelated process merely because its name matches. Inspection errors and corrupt or conflicting state are reported rather than silently discarded.

Instances started by older versions using `~/.llamactl/llama-server.pid` remain stoppable by their recorded port. Stopping a legacy instance prints a warning: its original creation identity was not recorded, so it cannot receive the same PID-reuse verification as a new instance. A stop in progress may upgrade the legacy record's representation while retaining its weaker-verification marker. Use the new version for all start/stop commands; do not mix old and new versions concurrently.

---

See also: [README](../README.md) · [Build & Install](./build.md) · [Cypher](../cypher/README.md)
