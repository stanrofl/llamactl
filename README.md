# llamactl

A CLI tool for launching and managing [llama.cpp](https://github.com/ggerganov/llama.cpp) with pre-configured model profiles.

Use a preset profile, or launch a Hugging Face model with generic server defaults:

```powershell
llamactl --model org/model-name
```

Custom models do not inherit a preset's context, sampling, MTP, repetition, or DRY settings. Use `--ctx` or `--temp` for explicit overrides.

## Build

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

### Linux and macOS (POSIX shell)

```sh
# Debug build
./build.sh

# Release build (stripped binary)
./build.sh --release

# Build to a custom output directory
./build.sh --out-dir ./bin

# Clean build artifacts
./build.sh --clean
```
