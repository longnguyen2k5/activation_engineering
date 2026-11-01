python scripts/alpha_steer/run_calc_matrix.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --benign_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt" `
    --harmful_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt" `
    --refusal_vector_path "data/refusal_vectors/Qwen2.5-1.5B-Instruct/refusal_vector.pt" `
    --output_file "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt"
