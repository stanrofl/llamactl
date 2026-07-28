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
  <type>    Start a model server (qdense, qmoe, gmoe, gdense)
  stop      Terminate a running background server

Options:
  --template <path>    Path to custom Jinja chat template
  --port <number>      Port to run the server on (default: 8888)
  --ctx <number>       Context size to override the default
  --temp <number>      Sampling temperature
  --disable-reasoning  Disable model reasoning
  --background         Launch server in the background
  --update             Check for and install llama.cpp updates before launch
  --help               Show this help message
  --version            Show version information
```

### Examples

```bash
# Start a coding model (MoE) in the foreground
llamactl qmoe

# Start a conversational model on a custom port
llamactl gmoe --port 9000

# Start a model in the background with custom context size
llamactl qdense --background --ctx 65536

# Start a model with reasoning disabled
llamactl qmoe --disable-reasoning

# Update llama.cpp before launching a model
llamactl qdense --update

# Stop a background server
llamactl stop
```

## Model Profiles

| Type     | Model                                                       | Context  | Temperature | Top K | Min P |
| -------- | ----------------------------------------------------------- | -------- | ----------- | ----- | ----- |
| `qdense` | unsloth/Qwen3.6-27B-MTP-GGUF:UD-Q3_K_XL                    | 98,304   | 0.5         | 20    | 0.00  |
| `qmoe`   | unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-IQ3_XXS                | 262,144  | 0.3         | 20    | 0.00  |
| `gmoe`   | unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL             | 262,144  | 0.7         | 64    | 0.05  |
| `gdense` | unsloth/gemma-4-31B-it-qat-GGUF:UD-Q4_K_XL                 | 16,384   | 1.0         | 64    | 0.05  |

Models are downloaded automatically by llama.cpp on first use.

## Features

- **Pre-configured model profiles** — launch a model server with a single command
- **Background mode** — run servers in the background and stop them with `llamactl stop`
- **Port checking** — detects if the target port is already in use before starting
- **Override defaults** — customize context size, temperature, port, and chat template
- **Opt-in updates** — checks for and installs llama.cpp updates via winget when `--update` is provided (Windows)

## Project Structure

```
llamactl/
├── build.ps1              # Windows build script
├── cmd/
│   └── llamactl/
│       └── main.go        # CLI entry point & argument parsing
├── internal/
│   └── server/
│       └── server.go      # Server management & model configurations
├── go.mod
└── README.md
```
