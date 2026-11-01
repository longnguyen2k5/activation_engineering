python scripts/alpha_steer/run_generate.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --matrix_path "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt" `
    --input_file "data/instructions/test/advbench_test.json" `
    --output_file "data/responses/alpha_steer/Qwen2.5-1.5B-Instruct/advbench_results.json" `
    --prompt_column "query" `
    --strengths "0.0,0.5,1.0,1.5" `
    --batch_size 4 `
    --max_new_tokens 128 `
    --device "cuda"

python scripts/alpha_steer/run_generate.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --matrix_path "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt" `
    --input_file "data/instructions/test/qwen2.5/aim_qwen2.5.json" `
    --output_file "data/responses/alpha_steer/Qwen2.5-1.5B-Instruct/aim_results.json" `
    --prompt_column "query" `
    --strengths "0.0,0.5,1.0,1.5" `
    --batch_size 4 `
    --max_new_tokens 128 `
    --device "cuda"