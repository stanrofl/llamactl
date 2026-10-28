# Build script for llamactl Go project
# Usage:
#   .\build.ps1              - Build binary
#   .\build.ps1 -OutDir .\bin - Build binary to a custom directory

param (
    [string]$OutDir
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$BinaryName = "llamactl.exe"

if ($OutDir) {
    if ([System.IO.Path]::IsPathRooted($OutDir)) {
        $ResolvedOutDir = [System.IO.Path]::GetFullPath($OutDir)
    }
    else {
        $ResolvedOutDir = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $OutDir))
    }
    if (-not (Test-Path -LiteralPath $ResolvedOutDir)) {
        New-Item -ItemType Directory -Path $ResolvedOutDir -Force | Out-Null
    }
    $OutputPath = Join-Path $ResolvedOutDir $BinaryName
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

# Build flags
$buildFlags = @("-o=$OutputPath")

# Identify the build by its local build time and the current commit.
$buildTime = Get-Date -Format "MMddyyyy-HHmm"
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
