# llamactl

A CLI tool for installing, updating, and running [llama.cpp](https://github.com/ggerganov/llama.cpp) (`llama-server`) with preset model profiles or custom Hugging Face models.

## Build & Install

### 1. Prerequisites

- **Go 1.21+** (to build `llamactl`)
- **Git**, **CMake**, and a **C/C++ toolchain** (Xcode Command Line Tools on macOS, Visual Studio C++ build tools on Windows, GCC/Clang on Linux)
- **GPU SDK**: Metal (included with Xcode tools on macOS) or CUDA Toolkit (Windows and Linux)
- **OpenSSL 3.0+ development files** (required for Hugging Face HTTPS downloads; set `CMAKE_PREFIX_PATH` if installed in a non-standard path)

### 2. Build `llamactl`

**macOS and Linux:**

```sh
./build.sh
# Or build for release to $HOME/bin:
./build.sh --release
```

**Windows (PowerShell):**

```powershell
.\build.ps1
# Or build for release to $HOME/bin:
.\build.ps1 -Release
```

### 3. Install `llama-server`

Clone `llama.cpp` into `~/workspace/llama.cpp` and build the managed `llama-server` binary:

```sh
llamactl install
```

To pull the latest `llama.cpp` `master` branch and rebuild:

```sh
llamactl update
```

To rebuild a specific revision, select its commit hash or llama.cpp build number:

```sh
llamactl update --commit 7aca0d2ea8d92b56911233b822db01f9fbb1ae50
llamactl update --build 11913
```

These selectors apply to that update only. A later bare `llamactl update` returns
to tracking `master`. Build numbers are resolved against all commits reachable
from fetched `master` history; a missing or ambiguous number is rejected.

## Usage

```sh
llamactl <profile> [options]
llamactl --model <org/model[:quant]> [options]
llamactl stop [--port <number>]
llamactl list
llamactl install
llamactl update [--commit <sha> | --build <number>]
llamactl help
llamactl version
```

### Profiles

Pass a preset profile name to start `llama-server` with pre-configured model and sampling settings:

- `agentic`
- `rp`
- `thinking`
- `va`
- `writing`

If options are provided without a profile name (for example, `llamactl --port 9000`), `va` is used by default.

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
| `--model <name>` | Hugging Face model (`org/repo` or `org/repo:quant`) using generic server defaults |
| `--port <number>` | Port to start or stop (default: `8888`, servers listen on `0.0.0.0`) |
| `--ctx <number>` | Override context size |
| `--temp <number>` | Override sampling temperature |
| `--template <path>` | Path to a custom Jinja chat template file |
| `--multimodal` | Enable multimodal projection (`mmproj` is disabled by default) |
| `--disable-reasoning` | Disable model reasoning (`--reasoning off`) |
| `--verbose` | Run in the foreground with console output instead of background mode (background logs: `~/.llamactl/llama-server-<port>.log`) |
