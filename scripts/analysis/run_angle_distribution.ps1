# ==============================================================================
# scripts/analysis/run_angle_distribution.ps1
# PowerShell Runner phân tích phân phối ngưỡng góc (Refusal vs. Over-refusal)
# ==============================================================================

param (
    [string]$PidEvalDir = "data/evaluations/pid_steer/qwen2.5",
    [string]$OutputDir = "figures/pid_steer"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "    [ANALYSIS] DEM PHAN PHOI NGUONG GOC (REFUSAL VS. OVER-REFUSAL)" -ForegroundColor Green
Write-Host "PID Eval Dir: $PidEvalDir"
Write-Host "Output Dir  : $OutputDir"
Write-Host "================================================================================" -ForegroundColor Cyan

python scripts/analysis/plot_angle_distribution.py `
    --pid_eval_dir $PidEvalDir `
    --output_dir $OutputDir
