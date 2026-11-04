param(
    [string]$ModelName = "Qwen/Qwen2.5-7B-Instruct",
    [string]$Nickname = "qwen2.5",
    [string]$LoopMode = "causal"
)

$HarmfulEmbeds = "data/embeddings/$Nickname/embeds_harmful_train_1000.pt"
$BenignJson = "data/instructions/train_val/benign_train.json"
if (-not (Test-Path $BenignJson) -and (Test-Path "data/instructions/train/benign_train.json")) {
    $BenignJson = "data/instructions/train/benign_train.json"
}
$BenignEmbeds = "data/embeddings/$Nickname/embeds_benign_train.pt"
$OutputFile = "data/pid_steering/$Nickname/pid_vectors.pt"

New-Item -ItemType Directory -Force -Path "data/pid_steering/$Nickname" | Out-Null

python scripts/pid_steer/run_calc_pid_vector.py `
    --model_name $ModelName `
    --harmful_embeds $HarmfulEmbeds `
    --benign_json $BenignJson `
    --benign_embeds $BenignEmbeds `
    --output_file $OutputFile `
    --kp 0.9 `
    --ki 0.01 `
    --kd 0.01 `
    --loop_mode $LoopMode `
    --device "auto" `
    --dtype "float16"

