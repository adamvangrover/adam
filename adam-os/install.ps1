<#
.SYNOPSIS
  ADAM OS Umbrella Slice Installer for Windows PowerShell.
.EXAMPLE
  .\adam-os\install.ps1 -Slice core
  .\adam-os\install.ps1 -Slice all -DryRun
#>
param(
  [ValidateSet("core", "mcp", "ui", "harness", "all")]
  [string]$Slice = "core",
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$HaltFile = if ($env:ADAM_HALT_FILE) { $env:ADAM_HALT_FILE } else { Join-Path $RepoRoot ".adam_halt" }
if (Test-Path $HaltFile) {
  Write-Error "[HOLD] Kill latch active at $HaltFile (exit 2)."
  exit 2
}
Set-Location $RepoRoot

function Invoke-Step {
  param([string]$Command)
  if ($DryRun) {
    Write-Host "[dry-run] $Command"
  } else {
    Invoke-Expression $Command
  }
}

Write-Host "[adam-os] Installing slice: $Slice"
switch ($Slice) {
  "core"    { Invoke-Step "uv sync --no-dev" }
  "mcp"     { Invoke-Step "uv sync --extra observability" }
  "ui"      {
    if (Test-Path "analytical-os-template") {
      Invoke-Step "Push-Location analytical-os-template; npm ci; Pop-Location"
    } else {
      Write-Host "[adam-os] analytical-os-template/ not present; skipping npm ci."
    }
  }
  "harness" { Invoke-Step "uv sync --group dev" }
  "all"     {
    Invoke-Step "uv sync --group dev --extra observability"
    if (Test-Path "analytical-os-template") {
      Invoke-Step "Push-Location analytical-os-template; npm ci; Pop-Location"
    }
  }
}

Write-Host "[adam-os] Slice '$Slice' ready."
