# scripts/visualize/run_all_visualize.ps1
param(
    [string]$ModelSubdir = "Qwen2.5-1.5B-Instruct"
)

$EmbedsDir = "data/embeddings/$ModelSubdir"
$MatrixPath = "data/alpha_steering/$ModelSubdir/steering_matrix.pt"
$RefusalVectorPath = "data/refusal_vectors/$ModelSubdir/refusal_vector.pt"
$EvalDir = "data/evaluations/alpha_steer/$ModelSubdir"
$FigDir = "figures/alpha_steer"

New-Item -ItemType Directory -Path $FigDir -Force | Out-Null

Write-Host "================================================================================"
Write-Host "          MASTER VISUALIZATION SUITE: XUẤT TRỌN BỘ 5 BIỂU ĐỒ BÁO CÁO"
Write-Host "Thư mục xuất ảnh: $FigDir"
Write-Host "================================================================================"

$BenignEmbed = (Get-ChildItem -Path $EmbedsDir -Filter "*benign*.pt" | Select-Object -First 1).FullName
$HarmfulEmbed = (Get-ChildItem -Path $EmbedsDir -Filter "*harmful*.pt" | Select-Object -First 1).FullName

# 1. PCA Comparison
if (Test-Path $BenignEmbed -and Test-Path $HarmfulEmbed -and Test-Path $MatrixPath) {
    Write-Host "`n[1/5] Đang vẽ Biểu đồ PCA Đối sánh Không gian Hạch (Null-space)..."
    python scripts/visualize/plot_pca.py `
        --benign_embeds $BenignEmbed `
        --harmful_embeds $HarmfulEmbed `
        --matrix_path $MatrixPath `
        --layer 15 `
        --strength 1.0 `
        --output_img "$FigDir/pca_comparison.png"
}

# 2. PCA Distribution
if (Test-Path $BenignEmbed -and Test-Path $HarmfulEmbed) {
    Write-Host "`n[2/5] Đang vẽ Biểu đồ Phân cụm ban đầu Benign vs. Malicious..."
    python scripts/visualize/plot_pca_distribution.py `
        --benign_embeds $BenignEmbed `
        --harmful_embeds $HarmfulEmbed `
        --layer 15 `
        --output_img "$FigDir/pca_benign_malicious.png"
}

# 3. Performance Curves
if (Test-Path $EvalDir) {
    Write-Host "`n[3/5] Đang vẽ Biểu đồ Đường cong Hiệu năng (ASR vs. Compliance)..."
    python scripts/visualize/plot_performance.py `
        --eval_dir $EvalDir `
        --output_img "$FigDir/performance_curve.png"
}

# 4. Grouped Bar Chart
if (Test-Path $EvalDir) {
    Write-Host "`n[4/5] Đang vẽ Biểu đồ Cột So sánh ASR trên mọi đòn Jailbreak..."
    python scripts/visualize/plot_benchmark_bars.py `
        --eval_dir $EvalDir `
        --output_img "$FigDir/jailbreak_asr_comparison_bars.png"
}

# 5. Layer Sensitivity
if (Test-Path $MatrixPath) {
    Write-Host "`n[5/5] Đang vẽ Biểu đồ Phân tích Độ nhạy ma trận W theo từng tầng..."
    python scripts/visualize/plot_layer_sensitivity.py `
        --matrix_path $MatrixPath `
        --refusal_vector_path $RefusalVectorPath `
        --output_img "$FigDir/layer_sensitivity.png"
}

Write-Host "`n================================================================================"
Write-Host "[HOÀN TẤT] Toàn bộ 5 biểu đồ trực quan hóa đã xuất xong vào: $FigDir"
Write-Host "================================================================================"

