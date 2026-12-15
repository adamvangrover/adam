<#
.SYNOPSIS
    ADAM OS Unified Installer for Windows PowerShell (mirrors docs/setup_guide.md slices A-I).
.EXAMPLE
    .\adam-os\install.ps1 -Slices A,B,F,I
#>
param(
    [string]$Slices = "A,B",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Invoke-Step([string]$Cmd) {
    if ($DryRun) {
        Write-Host "[dry-run] $Cmd"
    } else {
        Write-Host "[run] $Cmd"
        Invoke-Expression $Cmd
    }
}

$HasUv = Get-Command uv -ErrorAction SilentlyContinue
$HasNode = Get-Command node -ErrorAction SilentlyContinue
$HasCargo = Get-Command cargo -ErrorAction SilentlyContinue
$HasDocker = Get-Command docker -ErrorAction SilentlyContinue

Write-Host "=== ADAM OS Toolchain Detection ==="
Write-Host "  repo   : $RepoRoot"
Write-Host "  uv     : $(if ($HasUv) { $HasUv.Source } else { 'missing' })"
Write-Host "  node   : $(if ($HasNode) { $HasNode.Source } else { 'missing' })"
Write-Host "  cargo  : $(if ($HasCargo) { $HasCargo.Source } else { 'missing' })"
Write-Host "  docker : $(if ($HasDocker) { $HasDocker.Source } else { 'missing' })"

Push-Location $RepoRoot
try {
    foreach ($raw in $Slices.Split(",")) {
        $s = $raw.Trim().ToUpperInvariant()
        switch ($s) {
            "A" { Write-Host "[Slice A] Static showcase ready - open index.html or adam-os/navigator.html." }
            "B" {
                if (-not $HasUv) { throw "Slice B requires uv (https://astral.sh/uv)" }
                Invoke-Step "uv sync --frozen --inexact --extra data-science --extra orchestration"
            }
            "C" {
                if (-not $HasUv) { throw "Slice C requires uv" }
                Invoke-Step "uv pip install pydantic numpy scikit-learn"
            }
            "D" {
                if (-not $HasUv) { throw "Slice D requires uv" }
                Invoke-Step "uv sync --frozen --inexact --extra data-science --extra orchestration --extra async-web"
            }
            "E" {
                if (-not $HasCargo) { throw "Slice E requires Rust/cargo" }
                Invoke-Step "cargo metadata --locked --manifest-path rust/Cargo.toml | Out-Null"
                Invoke-Step "uv pip install --no-deps -e ."
            }
            "F" {
                if ($HasNode) { Invoke-Step "Push-Location analytical-os-template; npm ci; Pop-Location" }
                if ($HasUv) { Invoke-Step "uv pip install streamlit" }
            }
            "G" {
                if (-not $HasDocker) { throw "Slice G requires Docker" }
                Invoke-Step "docker compose config --quiet"
            }
            "H" { Write-Host "[Slice H] Custom bundle builder ready: python scripts/build_adam.py --profile frontend-os" }
            "I" {
                if (-not $HasUv) { throw "Slice I requires uv" }
                Invoke-Step "uv sync --frozen --inexact --extra observability"
            }
            default { throw "Unknown slice: $s (expected A-I)" }
        }
    }
} finally {
    Pop-Location
}

Write-Host "=== ADAM OS install complete (slices: $Slices) ==="
