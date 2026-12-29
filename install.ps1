# Windows installer for fuzzy-cli.
# Configures PowerShell $PROFILE, installs fuzzy.bat directory into user PATH, and runs --setup.
$ErrorActionPreference = "Stop"

$InstallDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$StorageDir = Join-Path $env:LOCALAPPDATA "fuzzy-cli"
New-Item -ItemType Directory -Force -Path $StorageDir | Out-Null

Write-Host "==> Installing fuzzy-cli from: $InstallDir"
Write-Host "==> Runtime storage directory: $StorageDir"

# 1. Run --setup using standalone binary or source Python
$LocalExe = Join-Path $InstallDir "fuzzy-engine.exe"
$LocalPy = Join-Path $InstallDir "fuzzy_cli.py"

if (Test-Path $LocalExe) {
    Write-Host "==> Running initial setup with fuzzy-engine.exe --setup..."
    & $LocalExe --setup
} elseif (Test-Path $LocalPy) {
    Write-Host "==> Running initial setup with python fuzzy_cli.py --setup..."
    python $LocalPy --setup
} else {
    throw "Neither fuzzy-engine.exe nor fuzzy_cli.py found in $InstallDir"
}

# 2. Add InstallDir to User PATH for fuzzy.bat / fuzzy-engine.exe (CMD support)
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @()
if ($UserPath) {
    $PathEntries = $UserPath -split ";" | Where-Object { $_ -ne "" }
}
if ($PathEntries -notcontains $InstallDir) {
    $NewPath = (@($PathEntries) + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "==> Added $InstallDir to your User PATH (for Command Prompt fuzzy.bat)"
} else {
    Write-Host "==> $InstallDir is already in your User PATH"
}

# 3. Wire PowerShell $PROFILE to dot-source fuzzy.ps1
$PsWrapper = Join-Path $InstallDir "fuzzy.ps1"
if (Test-Path $PsWrapper) {
    $ProfileDir = Split-Path -Parent $PROFILE
    if (-not (Test-Path $ProfileDir)) {
        New-Item -ItemType Directory -Force -Path $ProfileDir | Out-Null
    }
    if (-not (Test-Path $PROFILE)) {
        New-Item -ItemType File -Force -Path $PROFILE | Out-Null
    }
    $SourceLine = ". `"$PsWrapper`""
    $ProfileContent = Get-Content -Path $PROFILE -Raw -ErrorAction SilentlyContinue
    if ($ProfileContent -and $ProfileContent.Contains($PsWrapper)) {
        Write-Host "==> PowerShell profile already references fuzzy.ps1"
    } else {
        Add-Content -Path $PROFILE -Value "`n# fuzzy-cli shell integration`n$SourceLine"
        Write-Host "==> Added fuzzy.ps1 integration to $PROFILE"
    }
}

Write-Host ""
Write-Host "Done! Restart PowerShell (or run '. `$PROFILE') and try:"
Write-Host "  fuzzy where is app.py"
