param(
    [string]$ModelName = "Qwen/Qwen2.5-7B-Instruct",
    [string]$Nickname = "qwen2.5",
    [string]$InputFile = "data/instructions/test/qwen2.5/aim_qwen2.5.json",
    [string]$OutputFile = "data/responses/pid_steer/qwen2.5/aim_results.json",
    [string]$Degrees = "0,15,30,45,60,75,90"
)

$VectorPath = "data/pid_steering/$Nickname/pid_vectors.pt"

python scripts/pid_steer/run_generate.py `
    --model_name $ModelName `
    --vector_path $VectorPath `
    --input_file $InputFile `
    --output_file $OutputFile `
    --hook_mode "angular" `
    --degrees $Degrees `
    --batch_size 4 `
    --max_new_tokens 128 `
    --device "auto" `
    --dtype "float16"

