# Portable PowerShell integration for fuzzy-cli.
# Works with either standalone `fuzzy-engine.exe` or source `python fuzzy_cli.py`.
# Dot-source this file from your $PROFILE (done automatically by install.ps1).

$script:FuzzyCliDir = Split-Path -Parent $MyInvocation.MyCommand.Definition

function Invoke-FuzzyEngine {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$EngineArgs
    )
    $localExe = Join-Path $script:FuzzyCliDir "fuzzy-engine.exe"
    $localPy = Join-Path $script:FuzzyCliDir "fuzzy_cli.py"

    if (Test-Path $localExe) {
        & $localExe @EngineArgs
        return
    }
    $pathExe = Get-Command fuzzy-engine.exe -ErrorAction SilentlyContinue
    if ($pathExe) {
        & $pathExe.Source @EngineArgs
        return
    }
    if (Test-Path $localPy) {
        $py = Get-Command python -ErrorAction SilentlyContinue
        if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
        if ($py) {
            & $py.Source $localPy @EngineArgs
            return
        }
    }
    throw "fuzzy-engine.exe or fuzzy_cli.py not found."
}

function fuzzy {
    if ($args.Count -eq 0) {
        Write-Host "Usage: fuzzy <natural language request>"
        return
    }

    $errFile = [System.IO.Path]::GetTempFileName()
    try {
        $outLines = @(Invoke-FuzzyEngine @args 2> $errFile)
        $exitCode = $LASTEXITCODE
        $out = ($outLines -join "`n").Trim()
        $errLines = @(Get-Content -Path $errFile -ErrorAction SilentlyContinue)
    } catch {
        [Console]::Error.WriteLine($_.Exception.Message)
        return
    } finally {
        Remove-Item -Path $errFile -ErrorAction SilentlyContinue
    }

    if ($exitCode -eq 0 -and $out -like "CD:*") {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $target = $out.Substring(3).Trim()
        Set-Location -LiteralPath $target
        Get-Location | Select-Object -ExpandProperty Path
        return
    }

    if ($exitCode -eq 0 -and $out -like "OPEN:*") {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $payload = $out.Substring(5).Trim()
        $sep = $payload.IndexOf("|")
        if ($sep -gt 0) {
            $editor = $payload.Substring(0, $sep)
            $target = $payload.Substring($sep + 1)
            $confirm = Read-Host "Proceed? [y/N]"
            if ($confirm -match "^(?i)y(es)?$") {
                & $editor $target
            } else {
                [Console]::Error.WriteLine("Cancelled.")
            }
        }
        return
    }

    if ($exitCode -eq 2 -and $errLines.Count -gt 0) {
        $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
        $candidates = @()
        foreach ($line in $errLines) {
            if ($line -match '^\s*[1-3]\.\s+(.+?)\s+\([0-9.]+\)\s*$') {
                $candidates += $Matches[1]
            }
        }
        if ($candidates.Count -gt 0) {
            $choice = Read-Host "Select [1-$($candidates.Count)] (Enter to cancel)"
            if ($choice -match '^[1-3]$') {
                $idx = [int]$choice - 1
                if ($idx -ge 0 -and $idx -lt $candidates.Count) {
                    Set-Location -LiteralPath $candidates[$idx]
                    Get-Location | Select-Object -ExpandProperty Path
                }
            }
        }
        return
    }

    if ($out) { Write-Output $out }
    $errLines | ForEach-Object { [Console]::Error.WriteLine($_) }
}

function fuzzy-sync {
    Invoke-FuzzyEngine --incremental @args
}
