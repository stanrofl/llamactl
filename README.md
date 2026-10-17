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
# Or output to a specific directory (e.g. ~/.local/bin):
./build.sh --out-dir ~/.local/bin
```

**Windows (PowerShell):**

```powershell
.\build.ps1
# Or output to a specific directory:
.\build.ps1 -OutDir .\bin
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

## Usage

```sh
llamactl <profile> [options]
llamactl --model <org/model[:quant]> [options]
llamactl stop
llamactl install
llamactl update
```

### Profiles

Pass a preset profile name to start `llama-server` with pre-configured model and sampling settings:

- `general`
- `agentic`
- `thinking`
- `creative`
- `rp`

If options are provided without a profile name (for example, `llamactl --port 9000`), `general` is used by default.

### Examples

```sh
# Start the general profile in the background (default port: 8888)
llamactl general

# Start a specific profile on a custom port
llamactl creative --port 9000

# Run in the foreground with console output
llamactl thinking --verbose

# Launch a custom Hugging Face model with generic server defaults
llamactl --model unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL --ctx 32768 --temp 0.7

# Stop the running background server
llamactl stop
```

Options can appear before or after the profile name, and `--flag=value` syntax is supported. A profile name cannot be combined with `--model`.

### Options

| Option | Description |
| :--- | :--- |
| `--model <name>` | Hugging Face model (`org/repo` or `org/repo:quant`) using generic server defaults |
| `--port <number>` | Server port (default: `8888`, listens on `0.0.0.0`) |
| `--ctx <number>` | Override context size |
| `--temp <number>` | Override sampling temperature |
| `--template <path>` | Path to a custom Jinja chat template file |
| `--multimodal` | Enable multimodal projection (`mmproj` is disabled by default) |
| `--disable-reasoning` | Disable model reasoning (`--reasoning off`) |
| `--verbose` | Run in the foreground with console output instead of background mode (logs to `~/.llamactl/llama-server.log` in background mode) |
| `--help`, `-h` | Show help |
| `--version` | Show version information |
