python scripts/visualize/plot_pca.py `
    --benign_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt" `
    --harmful_embeds "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt" `
    --matrix_path "data/alpha_steering/Qwen2.5-1.5B-Instruct/steering_matrix.pt" `
    --layer 15 `
    --strength 1.0 `
    --num_samples 300 `
    --output_img "figures/alpha_steer/pca_comparison.png"

