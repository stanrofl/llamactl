# Build script for llamactl Go project
# Usage:
#   .\build.ps1              - Build debug binary
#   .\build.ps1 -release     - Build release binary (stripped)
#   .\build.ps1 -clean       - Remove all build artifacts
#   .\build.ps1 -OutDir .\bin - Build binary to a custom directory

param (
    [switch]$Release,
    [switch]$Clean,
    [string]$OutDir
)

$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$BinaryName = "llamactl.exe"

if ($OutDir) {
    if (-not (Test-Path $OutDir)) {
        New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    }
    $OutputPath = Join-Path $OutDir $BinaryName
}
else {
    $OutputPath = Join-Path $ProjectRoot $BinaryName
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  llamactl Build Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if Go is installed
$goVersion = go version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Go is not installed or not in PATH." -ForegroundColor Red
    exit 1
}
Write-Host "Go: $goVersion" -ForegroundColor Green

# Handle clean action
if ($Clean) {
    Write-Host "Cleaning build artifacts..." -ForegroundColor Yellow
    $cleanPaths = @(
        $OutputPath,
        (Join-Path $ProjectRoot "*.exe")
    )
    foreach ($path in $cleanPaths) {
        if (Test-Path $path) {
            Remove-Item -Path $path -Force
            Write-Host "Removed: $path" -ForegroundColor DarkYellow
        }
    }
    Write-Host "Clean complete." -ForegroundColor Green
    exit 0
}

# Build flags
$buildFlags = @("-buildmode=exe")
$timestamp = Get-Date -Format "yyMMddHHmm"
$ldflags = "-X main.version=$timestamp"
if ($Release) {
    $ldflags += " -s -w"
    Write-Host "Building release binary (stripped)..." -ForegroundColor Yellow
}
else {
    Write-Host "Building debug binary..." -ForegroundColor Yellow
}
$buildFlags += "-ldflags=$ldflags"

# Set output path
if ($OutDir) {
    $buildFlags += "-o=$OutputPath"
}

# Build
Write-Host "Running: go build $($buildFlags -join ' ') ./cmd/llamactl" -ForegroundColor Gray
Write-Host "Version: $timestamp" -ForegroundColor DarkGray
go build $buildFlags ./cmd/llamactl
if ($LASTEXITCODE -ne 0) {
    Write-Host "Build failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Build successful!" -ForegroundColor Green
Write-Host "Binary: $OutputPath" -ForegroundColor Cyan
