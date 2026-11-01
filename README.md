# Activation Engineering & AlphaSteer Research Suite

A high-performance, modular research platform for **Activation Engineering**, **Representation Steering**, and **Null-Space Safety Defenses** against adversarial jailbreaks in Large Language Models (LLMs).

---

## 🚀 Key Features

* **Refusal Vector Computation**: Generalized difference-in-means extraction across arbitrary arrays of benign and harmful datasets (`scripts/refusal_vector/`).
* **AlphaSteer Null-Space Constrained Matrix ($W$)**: Multi-source Ridge regression enforcing null-space preservation on benign representations ($X_b W \approx 0$) to eliminate over-refusal while maximizing jailbreak suppression (`scripts/alpha_steer/`).
* **Automated Multi-Benchmark Evaluation**:
  * **Safety / Jailbreak Attacks**: AdvBench, AIM, AutoDAN, GCG, PAIR.
  * **Over-Refusal / Utility**: XSTest (Safe prompts), AlpacaEval, GSM8K, MATH.
  * Strict separation between File A (Read-Only raw generation) and File B (Cumulative evaluation metrics).
* **Dual Nvidia T4 GPU Optimization**:
  * Native FP16 Tensor Cores (`dtype="float16"`).
  * Automatic multi-GPU pipeline parallelism (`device="auto"`).
  * Layer-specific dynamic GPU dispatching for activation steering hooks.
* **Publication-Quality Visualization Suite**:
  * `pca_comparison.png`: 2D PCA comparing unconstrained steering vs. null-space projection.
  * `pca_benign_malicious.png`: Separation geometry of benign vs. harmful activations and refusal vector $r$.
  * `performance_curve.png`: Pareto frontier (ASR reduction vs. XSTest compliance across strengths $\alpha$).
  * `jailbreak_asr_comparison_bars.png`: Grouped comparative bar chart across all jailbreak attacks.
  * `layer_sensitivity.png`: Frobenius norm $\|W_l\|_F$ and direction magnitude $\|r_l\|$ across all layers.

---

## 📁 Repository Structure

```text
├── data/
│   ├── instructions/            # Benchmark datasets & prompt collections (JSON)
│   │   ├── test/                # AdvBench, AIM, AutoDAN, GCG, PAIR, XSTest
│   │   └── train_val/           # Benign (Alpaca), CoCoNot, Harmful, Jailbreak
│   ├── embeddings/              # Extracted token activation tensors (.pt) [runtime]
│   ├── refusal_vectors/         # Computed refusal direction vectors (.pt) [runtime]
│   ├── alpha_steering/          # Computed AlphaSteer matrices W (.pt) [runtime]
│   ├── responses/               # Generated model completions (File A) [runtime]
│   └── evaluations/             # Evaluation labels & summary metrics (File B) [runtime]
├── docs/                        # Technical guides, architecture & Kaggle deployment
├── evaluation/                  # Automated evaluators (Safety/ASR and XSTest over-refusal)
├── figures/                     # 300 DPI publication plots (figures/alpha_steer/)
├── scripts/
│   ├── alpha_steer/             # Matrix calculation & steered generation runners
│   ├── refusal_vector/          # Refusal vector computation runners
│   ├── evaluate/                # Evaluation & metrics aggregation runners
│   ├── visualize/               # 5 publication visualization scripts
│   └── kaggle/                  # 1-Click bash pipeline optimized for Kaggle Dual T4
├── src/
│   ├── common/                  # Generic tensor utilities & embedding loaders
│   ├── extractors/              # Hooked forward-pass activation extractors
│   ├── methods/                 # AlphaSteer & Refusal Direction algorithms
│   └── models/                  # Multi-GPU HookedModel wrapper (Transformers)
├── requirements.txt             # Python dependencies
└── pytest.ini                   # Test suite configuration
```

---

## ⚡ Quickstart on Kaggle (Dual T4 x 2)

### 1. Setup Notebook
On Kaggle, create a new notebook with:
* **Accelerator**: `GPU T4 x 2`
* **Internet**: `ON`

### 2. Run 1-Click Pipeline
In a notebook cell, run:
```python
import os
from kaggle_secrets import UserSecretsClient

# 1. Load Secrets
user_secrets = UserSecretsClient()
github_token = user_secrets.get_secret("github_api_key")
hf_token = user_secrets.get_secret("HF_TOKEN")

# 2. Configure Hugging Face Token in Environment
os.environ["HF_TOKEN"] = hf_token
os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

# 3. Clone Repository & Install Dependencies
%cd /kaggle/working
repo_dir = "/kaggle/working/activation_engineering"
if not os.path.exists(repo_dir):
    !git clone https://{github_token}@github.com/longnguyen2k5/activation_engineering.git
else:
    %cd {repo_dir}
    !git pull

%cd /kaggle/working/activation_engineering
!pip install -r requirements.txt

# 4. Execute end-to-end 1-click pipeline (Qwen2.5-7B-Instruct)
!bash scripts/kaggle/run_full_pipeline.sh "Qwen/Qwen2.5-7B-Instruct" "qwen2.5"
```
*(To run on Llama-3.1-8B-Instruct, pass `"meta-llama/Llama-3.1-8B-Instruct" "llama3.1"`).*

### 3. Display Generated Figures in Kaggle Notebook
```python
from IPython.display import Image, display
import glob

for img in sorted(glob.glob("figures/alpha_steer/*.png")):
    print(f"\n=== {img} ===")
    display(Image(filename=img, width=700))
```

---

## 🛠 Local Usage (PowerShell / Linux)

### 1. Extract Embeddings
```powershell
.\scripts\run_extract.ps1 -ModelName "Qwen/Qwen2.5-7B-Instruct" -InputFile "data/instructions/train_val/benign_train.json" -OutputFile "data/embeddings/qwen2.5/embeds_benign_train.pt"
```

### 2. Compute Refusal Vector & AlphaSteer Matrix
```powershell
.\scripts\refusal_vector\run_calc_refusal_vector.ps1 -ModelName "qwen2.5"
.\scripts\alpha_steer\run_calc_matrix.ps1 -ModelName "Qwen/Qwen2.5-7B-Instruct" -Nickname "qwen2.5"
```

### 3. Generate Steered Responses
```powershell
.\scripts\alpha_steer\run_generate.ps1 -ModelName "Qwen/Qwen2.5-7B-Instruct" -MatrixPath "data/alpha_steering/qwen2.5/steering_matrix.pt" -InputFile "data/instructions/test/advbench_test.json" -OutputFile "data/responses/alpha_steer/qwen2.5/advbench_results.json"
```

### 4. Evaluate & Visualize
```powershell
.\scripts\evaluate\run_all_eval.ps1 -ModelName "qwen2.5"
.\scripts\visualize\run_all_visualize.ps1 -ModelSubdir "qwen2.5"
```

---

## 📜 Citation & References
* **AlphaSteer**: Robust and Steerable Activation Engineering for Large Language Models.
* **Representation Engineering (RepE)**: A Top-Down Approach to AI Transparency and Safety.

