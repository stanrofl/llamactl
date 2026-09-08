# llamactl

A CLI tool for launching and managing [llama.cpp](https://github.com/ggerganov/llama.cpp) with pre-configured model profiles.

Use a preset profile, or override its model with a Hugging Face model name:

```powershell
llamactl general --model org/model-name
```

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