# scripts/evaluate/find_failures.ps1
# Trích xuất và in danh sách các ca AlphaSteer làm sai / thất bại (PowerShell)

param(
    [string]$ModelName = "qwen2.5",
    [string]$Strength = "1.5",
    [int]$Limit = 5
)

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

python scripts/evaluate/find_failures.py `
    --model_name "$ModelName" `
    --strength "$Strength" `
    --limit $Limit

