# Build script for llamactl Go project
# Usage:
#   .\build.ps1                  - Build binary
#   .\build.ps1 -Release         - Build binary to $HOME/bin
#   .\build.ps1 -WithCypher      - Also build optional cypher coding agent

param (
    [switch]$Release,
    [switch]$WithCypher
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$BinaryName = "llamactl.exe"

$OutputDir = $ProjectRoot
if ($Release) {
    $OutputDir = Join-Path $HOME "bin"
    if (-not (Test-Path -LiteralPath $OutputDir)) {
        New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
    }
}
$OutputPath = Join-Path $OutputDir $BinaryName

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

# Build flags
$buildFlags = @("-o=$OutputPath")

# Identify the build by its local build time and the current commit.
$buildTime = Get-Date -Format "yyyyMMddHHmm"
$commitHash = $null
if (Get-Command git -ErrorAction SilentlyContinue) {
    try {
        $commitHash = git -C $ProjectRoot rev-parse --verify HEAD 2>$null
        if ($LASTEXITCODE -ne 0) { $commitHash = $null }
    }
    catch {
        $commitHash = $null
    }
}
if ($commitHash) {
    $commitHash = ([string]$commitHash).Trim()
    if ($commitHash.Length -ge 8) {
        $commitHash = $commitHash.Substring(0, 8)
    }
    else {
        $commitHash = "unknown"
    }
}
else {
    $commitHash = "unknown"
}
$version = "$buildTime-$commitHash"
$ldflags = "-X main.version=$version"
Write-Host "Building binary..." -ForegroundColor Yellow
$buildFlags += "-ldflags=$ldflags"

# Build
Write-Host "Running: go build $($buildFlags -join ' ') ./cmd/llamactl" -ForegroundColor Gray
Write-Host "Version: $version" -ForegroundColor DarkGray
$buildExitCode = 0
Push-Location $ProjectRoot
try {
    go build $buildFlags ./cmd/llamactl
    $buildExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
if ($buildExitCode -ne 0) {
    Write-Host "Build failed." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "Build successful!" -ForegroundColor Green
Write-Host "Binary: $OutputPath" -ForegroundColor Cyan

if ($WithCypher) {
    Write-Host ""
    Write-Host "Building cypher..." -ForegroundColor Yellow
    $cargoVersion = cargo --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: Cargo is not installed or not in PATH (required for -WithCypher)." -ForegroundColor Red
        exit 1
    }
    Write-Host "Cargo: $cargoVersion" -ForegroundColor Green
    $cypherManifest = Join-Path $ProjectRoot "cypher\Cargo.toml"
    cargo build --release --manifest-path $cypherManifest
    if ($LASTEXITCODE -ne 0) {
        Write-Host "cypher build failed." -ForegroundColor Red
        exit 1
    }
    $cypherBuilt = Join-Path $ProjectRoot "cypher\target\release\cypher.exe"
    if ($Release) {
        $cypherOutput = Join-Path $OutputDir "cypher.exe"
        Copy-Item -LiteralPath $cypherBuilt -Destination $cypherOutput -Force
        Write-Host "Cypher binary: $cypherOutput" -ForegroundColor Cyan
    }
    else {
        Write-Host "Cypher binary: $cypherBuilt" -ForegroundColor Cyan
    }
}
