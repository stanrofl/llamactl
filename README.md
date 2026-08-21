# llamactl

A CLI tool for launching and managing [llama.cpp](https://github.com/ggerganov/llama.cpp) model servers with pre-configured model profiles.

## Prerequisites

- **Go 1.21+** — required to build the project
- **llama-server** — the llama.cpp server binary must be installed and available in your `PATH`

  ```powershell
  winget install llama.cpp
  ```

## Building

### Windows (PowerShell)

```powershell
# Debug build
.\build.ps1

# Release build (stripped binary)
.\build.ps1 -release

# Build to a custom output directory
.\build.ps1 -OutDir .\bin

# Clean build artifacts
.\build.ps1 -clean
```

### Manual Build

```bash
go build ./cmd/llamactl
```

## Usage

```
Usage: llamactl <command> [options]

Commands:
  <type>    Start a model server (general, agentic, cw)
  stop      Terminate a running background server

Options:
  --template <path>    Path to custom Jinja chat template
  --port <number>      Port to run the server on (default: 8888)
  --ctx <number>       Context size to override the default
  --temp <number>      Sampling temperature
  --disable-reasoning  Disable model reasoning
  --background         Launch server in the background
  --update             Check for and install llama.cpp updates (standalone or before launch)
  --help               Show this help message
  --version            Show version information
```

### Examples

```bash
# Start a coding model in the foreground
llamactl agentic

# Start a conversational model on a custom port
llamactl general --port 9000

# Start a model in the background with custom context size
llamactl general --background --ctx 65536

# Start a model with reasoning disabled
llamactl agentic --disable-reasoning

# Update llama.cpp before launching a model
llamactl general --update

# Update llama.cpp without launching a model
llamactl --update

# Stop a background server
llamactl stop
```

## Model Profiles

| Type      | Model                                                                                               | Multimodal | Context  | Temperature | Top K | Top P | Min P | Repeat Penalty | DRY Base | DRY Multiplier |
| --------- | --------------------------------------------------------------------------------------------------- | ---------- | -------- | ----------- | ----- | ----- | ----- | -------------- | -------- | -------------- |
| `general` | unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL                                                     | on         | 262,144  | 0.7         | 64    | 0.95  | 0.00  | -              | -        | -              |
| `agentic` | unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL                                                               | on         | 131,072  | 0.3         | 20    | 0.95  | 0.00  | -              | -        | -              |
| `cw`      | llmfan46/gemma-4-Ortenzya-The-Creative-Wordsmith-31B-it-uncensored-heretic-GGUF:Q3_K_M            | on         | 32,768   | 1.0         | 0     | 1.0   | 0.08  | 1.2            | 2.0      | 1.2            |

Models are downloaded automatically by llama.cpp on first use.

## Features

- **Pre-configured model profiles** — launch a model server with a single command
- **Background mode** — run servers in the background and stop them with `llamactl stop`
- **Port checking** — detects if the target port is already in use before starting
- **Override defaults** — customize context size, temperature, port, and chat template
- **Opt-in updates** — checks for and installs llama.cpp updates via winget when `--update` is provided, with or without launching a model (Windows)
