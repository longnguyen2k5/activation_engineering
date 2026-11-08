param(
    [string]$Nickname = "qwen2.5",
    [string]$AlphaTarget = "1.5",
    [string]$PidTarget = "45.0"
)

$AlphaDir = "data/evaluations/alpha_steer/$Nickname"
$PidDir = "data/evaluations/pid_steer/$Nickname"
$OutputDir = "data/analysis/comparison_$Nickname"

if (-not (Test-Path $AlphaDir) -and (Test-Path "data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct")) {
    $AlphaDir = "data/evaluations/alpha_steer/Qwen2.5-1.5B-Instruct"
}

Write-Host "================================================================================"
Write-Host "    [RUN DIAGNOSE] KHỞI CHẠY PHÂN TÍCH & CHẨN ĐOÁN LỖI TỰ ĐỘNG"
Write-Host "Nickname     : $Nickname"
Write-Host "Alpha Target : α = $AlphaTarget"
Write-Host "PID Target   : θ = $PidTarget"
Write-Host "Output Dir   : $OutputDir"
Write-Host "================================================================================"

python scripts/analysis/diagnose_failures.py `
    --alpha_eval_dir $AlphaDir `
    --pid_eval_dir $PidDir `
    --output_dir $OutputDir `
    --alpha_target $AlphaTarget `
    --pid_target $PidTarget

