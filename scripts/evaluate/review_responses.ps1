# scripts/evaluate/review_responses.ps1
# Review Đầu vào - Đầu ra của AlphaSteer (Terminal & HTML)

param(
    [string]$ModelName = "qwen2.5",
    [string]$Strength = "1.5",
    [string]$Filter = "all",
    [int]$Limit = 5
)

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

python scripts/evaluate/review_responses.py `
    --model_name "$ModelName" `
    --strength "$Strength" `
    --filter "$Filter" `
    --limit $Limit
