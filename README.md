# llamactl

A CLI tool for launching and managing [llama.cpp](https://github.com/ggerganov/llama.cpp) with pre-configured model profiles.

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