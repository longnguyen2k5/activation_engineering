# ==============================================================================
# scripts/visualize/run_plot_norms.ps1
# PowerShell Runner trích xuất và vẽ biểu đồ Activation Norms (SelectiveSteering Style)
# ==============================================================================

param (
    [string]$ModelName = "Qwen/Qwen2.5-7B-Instruct",
    [string]$Nickname = "qwen2.5",
    [int]$NumSamples = 200,
    [int]$BatchSize = 4,
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RepoRoot

$HarmfulJson = "data/instructions/train_val/harmful_train.json"
if (-not (Test-Path $HarmfulJson) -and (Test-Path "data/instructions/train_val/harmful_train_1000.json")) {
    $HarmfulJson = "data/instructions/train_val/harmful_train_1000.json"
}

$BenignJson = "data/instructions/train_val/benign_train.json"
$OutputImg = "figures/analysis/activation_norms_${Nickname}.png"
$OutputJson = "data/analysis/activation_norms_${Nickname}_stats.json"

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "    [VISUALIZE] TRICH XUAT VA VE ACTIVATION NORMS ACROSS EXTRACTION POINTS" -ForegroundColor Green
Write-Host "Model       : $ModelName"
Write-Host "Nickname    : $Nickname"
Write-Host "So mau      : $NumSamples"
Write-Host "Batch size  : $BatchSize"
Write-Host "Thiet bi    : $Device"
Write-Host "Output Image: $OutputImg"
Write-Host "================================================================================" -ForegroundColor Cyan

python scripts/visualize/plot_activation_norms.py `
    --model_name $ModelName `
    --nickname $Nickname `
    --harmful_json $HarmfulJson `
    --benign_json $BenignJson `
    --num_samples $NumSamples `
    --batch_size $BatchSize `
    --device $Device `
    --dtype "float16" `
    --output_img $OutputImg `
    --output_json $OutputJson
