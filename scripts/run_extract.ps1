python scripts/run_extract.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --input_file "data/instructions/train_val/harmful_train_1000.json" `
    --prompt_column "query" `
    --output_file "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_harmful.pt" `
    --batch_size 4

python scripts/run_extract.py `
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" `
    --input_file "data/instructions/train_val/benign_train.json" `
    --prompt_column "query" `
    --output_file "data/embeddings/Qwen2.5-1.5B-Instruct/embeds_benign.pt" `
    --batch_size 4