python scripts/run_extract.py \
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" \
    --input_file "data/instructions/harmful_train.json" \
    --prompt_column "instruction" \
    --output_file "data/embeddings/qwen/embeds_harmful.pt" \
    --batch_size 4