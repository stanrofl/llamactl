# Build script for llamactl and cypher
# Usage:
#   .\build.ps1           - Build binaries
#   .\build.ps1 -Release  - Build and install binaries to %LOCALAPPDATA%\Programs\llamactl

param (
    [switch]$Release
)

$ErrorActionPreference = "Stop"

function Invoke-NativeCommand {
    param (
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command
    )
    $prevPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Command
    }
    finally {
        $ErrorActionPreference = $prevPreference
    }
}

$ProjectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$BinaryName = "llamactl.exe"

$OutputDir = $ProjectRoot
if ($Release) {
    $localAppData = $env:LOCALAPPDATA
    if ([string]::IsNullOrWhiteSpace($localAppData)) {
        $localAppData = [Environment]::GetFolderPath("LocalApplicationData")
    }
    if ([string]::IsNullOrWhiteSpace($localAppData)) {
        Write-Host "Error: LOCALAPPDATA is not set; cannot determine the release directory." -ForegroundColor Red
        exit 1
    }
    $OutputDir = Join-Path (Join-Path $localAppData "Programs") "llamactl"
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
if (-not (Get-Command go -ErrorAction SilentlyContinue)) {
    Write-Host "Error: Go is not installed or not in PATH." -ForegroundColor Red
    exit 1
}
$goVersion = Invoke-NativeCommand { go version 2>&1 }
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Go failed to run: $goVersion" -ForegroundColor Red
    exit 1
}
Write-Host "Go: $goVersion" -ForegroundColor Green

# Check if Cargo is installed
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "Error: Cargo is not installed or not in PATH." -ForegroundColor Red
    exit 1
}
$cargoVersion = Invoke-NativeCommand { cargo --version 2>&1 }
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Cargo failed to run: $cargoVersion" -ForegroundColor Red
    exit 1
}
Write-Host "Cargo: $cargoVersion" -ForegroundColor Green

# Build flags
$llamactlTmp = $null
$cypherTmp = $null
if ($Release) {
    $llamactlTmp = Join-Path $OutputDir ".llamactl.tmp.$PID.exe"
    $llamactlBuildPath = $llamactlTmp
}
else {
    $llamactlBuildPath = $OutputPath
}
$buildFlags = @("-o=$llamactlBuildPath")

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
Write-Host "Building llamactl..." -ForegroundColor Yellow
$buildFlags += "-ldflags=$ldflags"

# Build
Write-Host "Running: go build $($buildFlags -join ' ') ./cmd/llamactl" -ForegroundColor Gray
Write-Host "Version: $version" -ForegroundColor DarkGray
try {
    $buildExitCode = 0
    Push-Location $ProjectRoot
    try {
        Invoke-NativeCommand { go build $buildFlags ./cmd/llamactl }
        $buildExitCode = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    if ($buildExitCode -ne 0) {
        Write-Host "llamactl build failed." -ForegroundColor Red
        exit 1
    }

    Write-Host ""
    Write-Host "Building cypher..." -ForegroundColor Yellow
    $cypherManifest = Join-Path $ProjectRoot "cypher\Cargo.toml"
    $cypherTargetDir = Join-Path $ProjectRoot "cypher\target"
    Write-Host "Running: cargo build --release --locked --manifest-path $cypherManifest --target-dir $cypherTargetDir" -ForegroundColor Gray
    Invoke-NativeCommand { cargo build --release --locked --manifest-path $cypherManifest --target-dir $cypherTargetDir }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "cypher build failed." -ForegroundColor Red
        exit 1
    }
    $cypherBuilt = Join-Path $cypherTargetDir "release\cypher.exe"
    if ($Release) {
        $cypherOutput = Join-Path $OutputDir "cypher.exe"
        $cypherTmp = Join-Path $OutputDir ".cypher.tmp.$PID.exe"
        Copy-Item -LiteralPath $cypherBuilt -Destination $cypherTmp -Force
        Move-Item -LiteralPath $llamactlTmp -Destination $OutputPath -Force
        $llamactlTmp = $null
        Move-Item -LiteralPath $cypherTmp -Destination $cypherOutput -Force
        $cypherTmp = $null
    }
    else {
        $cypherOutput = $cypherBuilt
    }
}
finally {
    if ($llamactlTmp -and (Test-Path -LiteralPath $llamactlTmp)) {
        Remove-Item -LiteralPath $llamactlTmp -Force -ErrorAction SilentlyContinue
    }
    if ($cypherTmp -and (Test-Path -LiteralPath $cypherTmp)) {
        Remove-Item -LiteralPath $cypherTmp -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "Build successful!" -ForegroundColor Green
Write-Host "llamactl binary: $OutputPath" -ForegroundColor Cyan
Write-Host "cypher binary:   $cypherOutput" -ForegroundColor Cyan

if ($Release) {
    $normalizedOut = $OutputDir.Trim().TrimEnd('\', '/')
    $inPath = $false
    foreach ($entry in ($env:PATH -split ';')) {
        $normalizedEntry = $entry.Trim().TrimEnd('\', '/')
        if (-not [string]::IsNullOrEmpty($normalizedEntry) -and $normalizedEntry -ieq $normalizedOut) {
            $inPath = $true
            break
        }
    }
    if (-not $inPath) {
        Write-Host ""
        Write-Host "Note: $OutputDir is not in your PATH." -ForegroundColor Yellow
        Write-Host "To run llamactl and cypher from anywhere, add it to your User PATH and restart your terminal:" -ForegroundColor Yellow
        Write-Host "  `$userPath = [string][Environment]::GetEnvironmentVariable('Path', 'User')" -ForegroundColor Gray
        Write-Host "  `$updated = if ([string]::IsNullOrWhiteSpace(`$userPath)) { '$OutputDir' } else { (`$userPath.TrimEnd(';') + ';$OutputDir') }" -ForegroundColor Gray
        Write-Host "  [Environment]::SetEnvironmentVariable('Path', `$updated, 'User')" -ForegroundColor Gray
    }
}
