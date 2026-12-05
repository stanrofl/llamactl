# llamactl

A CLI tool for installing, updating, and running [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`) and [Splash](https://github.com/incoai/splash) (`splash`) with preset model profiles or custom Hugging Face models.

## Build & Install

### 1. Prerequisites

- **Go 1.21+** (to build `llamactl`)
- **Git**, **CMake**, and a **C/C++ toolchain** (Xcode Command Line Tools on macOS, Visual Studio C++ build tools on Windows, GCC/Clang on Linux)
- **GPU SDK**: Metal (included with Xcode tools on macOS) or CUDA Toolkit (Windows and Linux)
- **OpenSSL 3.0+ development files** (required for `llama.cpp` Hugging Face HTTPS downloads; set `CMAKE_PREFIX_PATH` if installed in a non-standard path)
- **Splash (Apple Silicon only)**: macOS 26.4+. Building from source requires full Xcode with Metal tools (`metal` / `metallib`) and **Python 3.12, 3.13, or 3.14**; when source build tooling is missing, `llamactl` automatically falls back to Homebrew (`incoai/tap/splash`).

### 2. Build `llamactl`

**macOS and Linux:**

```sh
./build.sh
# Or build for release to $HOME/bin:
./build.sh --release
# Include the optional cypher coding agent (requires Rust/Cargo):
./build.sh --release --with-cypher
```

**Windows (PowerShell):**

```powershell
.\build.ps1
# Or build for release to $HOME/bin:
.\build.ps1 -Release
# Include the optional cypher coding agent (requires Rust/Cargo):
.\build.ps1 -Release -WithCypher
```

### 3. Install Inference Engines

Clone and build the managed inference engines (`~/workspace/llama.cpp` and, on Apple Silicon, `~/workspace/splash`, falling back to `brew install incoai/tap/splash` if Xcode Metal tools or Python 3.12–3.14 are unavailable):

```sh
llamactl install
# Or install a single engine:
llamactl install --engine llama.cpp
llamactl install --engine splash
```

To pull the latest default branch (`master` for `llama.cpp`, `main` for `splash`) and rebuild:

```sh
llamactl update
llamactl update --engine splash
llamactl update --engine llama.cpp
```

To rebuild a specific revision, select a commit hash (either engine) or `llama.cpp` build number:

```sh
llamactl update --commit 7aca0d2ea8d92b56911233b822db01f9fbb1ae50
llamactl update --build 11913
llamactl update --engine splash --commit <sha-or-tag>
```

These selectors apply to that update only. A later bare `llamactl update` returns
to tracking the engine's default branch (`master` / `main`). `llama.cpp` build
numbers are resolved against all commits reachable from fetched `master`
history; a missing or ambiguous number is rejected.

## Usage

```sh
llamactl <profile> [options]
llamactl --model <org/model[:quant]> [options]
llamactl cypher [<profile>] [options] [-- <cypher-args...>]
llamactl stop [--port <number>]
llamactl list
llamactl install [--engine <llama.cpp|splash|all>]
llamactl update [--engine <llama.cpp|splash|all>] [--commit <sha> | --build <number>]
llamactl help
llamactl version
```

### Profiles

Pass a preset profile name to start an inference server with pre-configured model, engine, and sampling settings:

- `agentic` (uses `splash` on Apple Silicon, falls back to `llama.cpp` elsewhere)
- `rp` (`llama.cpp`)
- `thinking` (uses `splash` on Apple Silicon, falls back to `llama.cpp` elsewhere)
- `va` (`llama.cpp`)
- `writing` (`llama.cpp`)

If options are provided without a profile name (for example, `llamactl --port 9000`), `va` is used by default. You can override a profile's engine with `--engine llama.cpp` or `--engine splash`.

### Examples

```sh
# Start the va profile in the background (default port: 8888)
llamactl va

# Start a specific profile on a custom port
llamactl writing --port 9000

# Both instances can run at the same time; stop only the one on port 9000
llamactl stop --port 9000

# Run in the foreground with console output
llamactl thinking --verbose

# Launch a custom Hugging Face model with generic server defaults
llamactl --model unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL --ctx 32768 --temp 0.7

# Stop the background server on the default port (8888)
llamactl stop

# List tracked background servers
llamactl list

# Launch cypher (reuses a running server on --port or starts agentic; writing/rp/va launch in chat mode)
llamactl cypher

# Launch cypher with a writing profile (automatically uses --mode chat)
llamactl cypher writing

# Launch cypher with a custom port, ephemeral server, and pass-through cypher args
llamactl cypher --port 8889 --ephemeral -- --sandbox read-only "Fix failing unit tests"
```

Options can appear before or after the profile name, and `--flag=value` syntax is supported. A profile name cannot be combined with `--model`.

### Multiple instances

Each background instance is managed by its port. Start multiple instances on
different ports, subject to available GPU and system memory. Starting another
managed instance on an occupied port fails without changing its state or log.
All instances continue to listen on `0.0.0.0` for network-wide access.

Use `llamactl stop --port 9000` (or `llamactl --port 9000 stop`) to stop only that
instance. Bare `llamactl stop` always targets port `8888`; it does not select an
arbitrary instance or stop every instance. Only `--port` is accepted with `stop`.
Use `llamactl list` to show tracked background instances in port order, with
their model identifier, PID, running/stopping/stale/unknown status, and log path.
For older live records without a stored model identifier, `list` queries the
server endpoint when available. Legacy instances are marked as such. Corrupt
state and process-inspection errors are displayed and cause the command to
return an error rather than silently omit a record.
Foreground instances started with `--verbose` remain terminal-managed and
are not included in the list; they should be stopped from their terminal.
Instances started outside llamactl are not listed.

Background state and logs are stored separately for each port:

- `~/.llamactl/llama-server-<port>.json`: process identity and lifecycle state.
- `~/.llamactl/llama-server-<port>.log`: server output.
- `~/.llamactl/state.lock`: shared metadata lock; do not delete this file while
  commands are running.

Logs are retained after stopping and truncated when a new instance starts on
the same port. State changes are protected by a cross-process lock. New
instances record their executable and process creation identity so stale PID
files do not identify an unrelated process merely because its name matches.
Inspection errors and corrupt or conflicting state are reported rather than
silently discarded.

Instances started by older versions using `~/.llamactl/llama-server.pid` remain
stoppable by their recorded port. Their shared `llama-server.log` is preserved.
Stopping a legacy instance prints a warning: its original creation identity was
not recorded, so it cannot receive the same PID-reuse verification as a new
instance. A stop in progress may upgrade the legacy record's representation
while retaining its weaker-verification marker. Use the new version for all
start/stop commands; do not mix old and new versions concurrently.

### Options

| Option | Description |
| :--- | :--- |
| `--engine <name>` | Override the inference engine (`llama.cpp` or `splash`; `install`/`update` also accept `all`) |
| `--model <name>` | Hugging Face model (`org/repo` or `org/repo:quant`) using generic server defaults |
| `--port <number>` | Port to start or stop (default: `8888`, servers listen on `0.0.0.0`) |
| `--ctx <number>` | Override context size |
| `--temp <number>` | Override sampling temperature |
| `--template <path>` | Path to a custom Jinja chat template file |
| `--multimodal` | Enable multimodal projection (`mmproj` / vision is disabled by default) |
| `--disable-reasoning` | Disable model reasoning (`--reasoning off` / `--reasoning-effort none`) |
| `--ephemeral` | Stop the server when `cypher` exits (only if started by `llamactl cypher`) |
| `--verbose` | Run in the foreground with console output instead of background mode (background logs: `~/.llamactl/llama-server-<port>.log`) |
