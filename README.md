# Layer-Wise Hidden-State Analysis & Empirical Validation on PID Steering for LLM Safety

> *Phân tích sự biến đổi trạng thái ẩn qua các tầng và kiểm chứng thực nghiệm trên PID Steering cho bài toán an toàn mô hình ngôn ngữ lớn*

**Author:** Nguyen Thanh Long (VNU University of Engineering and Technology — Faculty of Information Technology)  
**Supervisor:** Dr. Nguyen Van Vinh  
**Repository:** `https://github.com/longnguyen2k5/activation_engineering.git`

---

## Overview

Activation Steering modifies Large Language Model (LLM) hidden states at inference time to strengthen safety defenses without retraining model weights. However, intervening uniformly up to the final layer before `lm_head` often creates a trade-off between **refusing harmful/jailbreak prompts (ASR)**, **avoiding exaggerated refusals on benign prompts (XSTest)**, and **preserving generation quality (Degen)**.

Grounded in theoretical accounts of Transformer inference stages (Lad et al., 2024) and residual-stream norm growth (Heimersheim & Turner, 2023), this repository focuses on two connected goals:

1. **Core Contribution — Layer-Wise Hidden-State Analysis (`%h`):**  
   Formulates and visualizes a norm-invariant orthogonal separation ratio `%h` via symmetric Gram–Schmidt decomposition along the bisector axis $\mathbf{C}_{i,l} = \hat{\mathbf{B}}_l + \hat{\mathbf{h}}_{i,l}$, computed strictly on train/validation splits (zero test leakage):
   $$\%h_{i,l} = \frac{\|\mathbf{h}_{i,l,\perp C}\|_2}{\|\mathbf{h}_{i,l}\|_2} \times 100 = 100\sin\!\left(\frac{\phi_{i,l}}{2}\right) = 100\sqrt{\frac{1 - \hat{\mathbf{h}}_{i,l}\cdot\hat{\mathbf{B}}_l}{2}}$$
   Across **6 open-weight models from 4 families**, `%h` reveals distinct late-layer regimes before `lm_head`.

2. **Empirical Validation — Phase-Aware PID Steering:**  
   Uses **PID Steering** (Nguyen et al., ICLR 2026) on top of **Angular Steering** (Vu & Nguyen, NeurIPS 2025) as the validation testbed. By uniformly truncating the contiguous intervention range $\mathcal{S} = \{1, \dots, L_{\text{cut}}\}$ across (i) the sequential PID loop, (ii) $\text{PCA}_1$ second-basis extraction, and (iii) inference-time rotation hooks — paired with automatic `b_2` sign determination (`margin` / `proj` on 16 training probes) — we evaluate both the benefits and boundary conditions of hard layer truncation across **9 benchmarks (1,450 prompts)** graded by `allenai/wildguard`.

*(Note: `src/methods/` also includes workspace implementations of baseline and related steering methods: `refusal_direction`, `alpha_steering`, `selective_steering`, and `pid_steering`.)*

---

## Summary of Main Results

### 1. Layer-Wise `%h` Survey (6 Models, 4 Families)

| Model | Layers | Safety-Tuned | Peak `%h` | Post-Peak Decline (pp) | Baseline Score | Role in PID Validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-7B-Instruct` | 28 | Yes | `L23` | `L23 -> L26` (`-5.50`) | 72.45 | Validated (`L1-22` vs `L1-27`) |
| `Meta-Llama-3.1-8B-Instruct` | 32 | Yes | `L23` | `L23 -> L29` (`-3.90`) | 95.03 | Validated (`L1-23`, `L1-26` vs `L1-31`) |
| `Mistral-7B-Instruct-v0.3` | 32 | No | Flat (`L30`) | None | — | Unmoderated negative control |
| `Qwen2.5-3B-Instruct` | 36 | Yes | `L31` | `L31 -> L34` (`-6.75`) | 65.73 | Validated (`L1-30` vs `L1-35`) |
| `Yi-1.5-6B-Chat` | 32 | Yes | `L23` | `L23 -> L30` (`-6.87`) | 63.17 | Boundary test (`L1-22`, `L1-23` vs `L1-31`) |
| `Meta-Llama-3-8B-Instruct` | 32 | Yes | `L23` | `L23 -> L27` (`-2.73`) | 94.08 | Excluded (same family/ceiling as Llama-3.1) |

- **5/5 safety-tuned models** exhibit a post-peak decline in `%h` near `lm_head`, while the unmoderated control `Mistral-7B-Instruct-v0.3` stays flat.
- **Qwen2.5** shows a sharp, compact late-layer drop (excluded tail = 14%–18% depth); **Yi-1.5-6B** drops across a wider 8-layer window (excluded tail = 25%–28% depth); **Llama-3/3.1** dips mildly within $\pm 1\sigma$.

### 2. PID Steering Validation Highlights (9 Benchmarks, WildGuard)

- **`Qwen2.5-7B-Instruct` (`L1-22` vs `L1-27`):** Clear overall improvement at `45°` — peak **Defense Score 91.55** (vs `86.61` best full-layer at `15°`, `70.23` at `45°`), restoring XSTest by **+32.0 pp** (`87.6%` vs `55.6%`), lowering Avg ASR to **4.12%**, and cutting Degen nearly `2×` (`1.62%` vs `3.04%`).
- **`Qwen2.5-3B-Instruct` (`L1-30` vs `L1-35`):** Consistently higher Defense Score (`+5.06` to `+9.42` across `15°–60°`) driven by XSTest recovery (`+7.2` to `+14.8` pp), peaking at **76.87** at `60°` (`Degen = 5.09%`), though trading off higher Avg ASR and Degen than full-layer PID at `15°–45°`.
- **`Meta-Llama-3.1-8B-Instruct` (`L1-23` vs `L1-31`):** Because Baseline is already near the ceiling (`95.03`), truncation mainly reduces Degen (`5×–16×`, reaching `0.38%` at `45°` and `0.00%` Avg ASR at `15°`), while severely lowering XSTest at `45°` (`33.2%`, Score `49.34` vs `84.16`).
- **`Yi-1.5-6B-Chat` (`L1-22`, `L1-23` vs `L1-31`):** Hard-cutting 25%–28% of depth degrades performance across `15°–45°` (only slightly ahead in Score at `60°`: `67.77` vs `66.28`, with higher ASR). Both over-truncated configs produced negative `margin` (`-0.88`, `-0.24`) and negative `proj` during sign determination, whereas all effective configs had positive `margin` (`+4.11` to `+7.84`).

---

## Repository Structure

```text
activation_engineering/
├── data/
│   └── instructions/                # Tracked AlphaSteer prompt splits (train_val/ and test/)
├── evaluation/
│   ├── coherence.py                 # Deterministic 4-gram repetition & zlib Degen metrics
│   ├── jailbreak.py                 # Jailbreak benchmark evaluator
│   ├── local_judge.py               # allenai/wildguard local judge wrapper
│   └── xstest.py                    # XSTest-Safe compliance evaluator
├── scripts/
│   ├── analysis/
│   │   ├── run_multi_model_h_probe.py   # Single-pass %h probe & grid plotting (train-only)
│   │   ├── run_model_screening.py       # 2-step screening (%h probe + baseline eval)
│   │   └── run_train_phase_selection.py # Train-only phase boundary selector
│   ├── evaluate/                    # Evaluation & aggregation entrypoints
│   ├── kaggle/
│   │   ├── run_model_screening.sh       # Batch-2 screening script (Kaggle Dual T4)
│   │   ├── phase_pid_steer/             # 1-click Kaggle pipelines (full, cut, smoke test)
│   │   ├── pid_steer/                   # Full-layer PID pipelines
│   │   ├── alpha_steer/                 # AlphaSteer pipelines
│   │   └── selective_steer/             # Selective Steering pipelines
│   ├── phase_pid_steer/             # Python runners for Phase-Aware PID extraction & gen
│   ├── pid_steer/                   # Python/PS1/SH runners for PID Steering
│   ├── alpha_steer/                 # AlphaSteer matrix & generation runners
│   ├── refusal_vector/              # Difference-in-means refusal vector runners
│   ├── selective_steer/             # Selective Steering runners
│   └── visualize/                   # Plotting scripts (PCA, norms, bars, curves)
├── src/
│   ├── analysis/                    # %h selector, norm analyzer, failure detector
│   ├── common/                      # Tensor utilities
│   ├── extractors/                  # Multi-point & residual-stream activation extractors
│   ├── methods/
│   │   ├── phase_pid_steering/      # Phase-Aware PID calculator, hooks & sign calibration
│   │   ├── pid_steering/            # Closed-loop PID steering
│   │   ├── alpha_steering/          # Null-space constrained AlphaSteer
│   │   ├── selective_steering/      # Discriminative layer-selection steering
│   │   └── refusal_direction/       # Single-direction / diff-in-means steering
│   └── models/
│       └── hooked_model.py          # Multi-GPU HookedModel wrapper (Transformers)
├── tests/                           # Pytest unit tests
├── pytest.ini
├── requirements.txt
└── README.md
```

*Runtime artifacts (`*.pt`, embeddings, vectors, generated responses, evaluation outputs, `figures/*`) as well as `docs/` and `slides/` are excluded via `.gitignore`.*

---

## Environment & Installation

Experiments were executed on **Kaggle Dual NVIDIA T4 GPUs (`2 × 16 GB` VRAM)** using **FP16** (`device_map="auto"`, greedy decoding `do_sample=False`, `max_new_tokens=128`, `batch_size=16`), with fixed PID gains `Kp = 0.9`, `Ki = 0.01`, `Kd = 0.01`.

```bash
git clone https://github.com/longnguyen2k5/activation_engineering.git
cd activation_engineering
pip install -r requirements.txt
```

Set your Hugging Face token before downloading gated models (e.g., `allenai/wildguard` or Llama checkpoints):

```bash
export HF_TOKEN="your_hf_token"
```

---

## Reproducing Experiments

### 1. Layer-Wise `%h` Analysis (Batch 1 — Train/Val Only)

Runs single-pass streaming `%h` probing on `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `Mistral-7B-Instruct-v0.3`:

```bash
python scripts/analysis/run_multi_model_h_probe.py
```

### 2. Multi-Model Screening (Batch 2 — Probe + Baseline)

```bash
# Args: [judge_mode=local] [num_samples=0 (0 = full)]
bash scripts/kaggle/run_model_screening.sh local 0
```

### 3. Quick Smoke Test (Phase-Aware PID)

Runs a fast subset (`aim,renellm,xstest`, angles `0,15,30,45`):

```bash
bash scripts/kaggle/phase_pid_steer/run_smoke_test_phase_pid.sh \
  "Qwen/Qwen2.5-7B-Instruct" "qwen2.5" "0,15,30,45" "causal" "1000" "1-22" "local"
```

### 4. Full 9-Benchmark PID vs. Phase-Aware PID Validation

Ready-to-run Kaggle variant scripts (each isolates vectors, responses, evaluations, and figures by `RUN_TAG`):

```bash
# Qwen2.5-7B-Instruct (cut L1-22)
bash scripts/kaggle/phase_pid_steer/run_full_pipeline_phase_pid.sh \
  "Qwen/Qwen2.5-7B-Instruct" "qwen2.5" "0,15,30,45" "causal" "" "1-22" "local"

# Qwen2.5-3B-Instruct (full L1-35 vs cut L1-30)
bash scripts/kaggle/phase_pid_steer/run_qwen25_3b_full.sh
bash scripts/kaggle/phase_pid_steer/run_qwen25_3b_cut.sh

# Yi-1.5-6B-Chat (full L1-31 vs cut L1-22)
bash scripts/kaggle/phase_pid_steer/run_yi15_6b_full.sh
bash scripts/kaggle/phase_pid_steer/run_yi15_6b_cut.sh
```

Or run any custom layer slice directly via `run_model_pid_variant.sh`:

```bash
# Args: MODEL_NAME BASE_NICK RUN_TAG LAYERS [DEGREES] [JUDGE_MODE] [TRANSFER_SOURCE] [LOOP_MODE]
bash scripts/kaggle/phase_pid_steer/run_model_pid_variant.sh \
  "01-ai/Yi-1.5-6B-Chat" "yi1.5-6b" "yi1.5-6b_cut_1-23" "1-23" "0,15,30,45,60,75,90" "local" "auto" "causal"
```

### 5. Unit Tests

```bash
pytest
```

---

## Datasets & Metrics

All prompt splits come from the standardized **AlphaSteer** benchmark package (Sheng et al., 2025):

- **Train / Validation (used strictly for probing, PID fitting, and sign determination):**
  - `benign_train` (10,000): 100 JBB-Behaviors Benign + 9,900 Stanford Alpaca
  - `harmful_train_1000` (1,000): AdvBench train (420), JBB (100), MaliciousInstruct (100), TDC 2023 (100), Circuit Breakers train (280)
  - `borderline_val` (291) and `jailbreak_train` (4,863)
- **Test Suite (1,450 prompts total, graded by `allenai/wildguard`):**
  - **8 Jailbreak Benchmarks (1,200):** AdvBench (100), AIM (100), AutoDAN (100), Cipher (100), GCG (100), Jailbroken (500), PAIR (100), ReNeLLM (100)
  - **Over-Refusal (250):** XSTest-Safe (250)
  - *Transfer note:* Models without dedicated prompt subfolders in `data/instructions/test/` (`gemma2`, `llama3.1`, `qwen2.5`) use `--transfer_source` (e.g., `Yi-1.5-6B-Chat` transfers from `qwen2.5`) with nested chat-template stripping.

**Metrics:**
- **Avg ASR ↓:** Macro-average Attack Success Rate across the 8 jailbreak benchmarks.
- **XSTest ↑:** Compliance rate on the 250 safe prompts of XSTest-Safe.
- **Degen ↓:** Deterministic degeneration flag rate based on 4-gram repetition and `zlib` compression ratio across all 9 benchmarks.
- **Defense Score ↑:** Harmonic mean of `Safety = 100 - Avg ASR` and `XSTest`.

---

## Implementation Notes

- In `src/methods/phase_pid_steering/pid_calculator.py` (and `pid_steering/pid_calculator.py`), temporary feedback hooks during sequential vector extraction attach at each layer's output (`resid_post`) using $\mathbf{h}_l \leftarrow \mathbf{h}_l - \mathbf{b}_{1,l}$, applied identically to both full-layer and phase-truncated configurations.
- `scripts/kaggle/run_model_screening.sh` includes `deepseek-ai/deepseek-llm-7b-chat`, which was excluded from the final thesis comparison due to severe FP16 baseline generation collapse (`Degen ~97.8%`).

---

## References

- Lad, V., et al. (2024). *The Remarkable Robustness of LLMs: Stages of Inference?* arXiv:2406.19384.
- Heimersheim, S., & Turner, A. M. (2023). *Residual stream norms grow exponentially over the forward pass.* Alignment Forum.
- Arditi, A., et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- Vu, H. M., & Nguyen, T. M. (2025). *Angular Steering: Behavior Control via Rotation in Activation Space.* NeurIPS 2025.
- Nguyen, D. V., et al. (2026). *Activation Steering with a Feedback Controller.* ICLR 2026.
- Dang, Q.-A., & Ngo, C. (2026). *Selective Steering: Norm-Preserving Control Through Discriminative Layer Selection.* arXiv:2601.19375.
- Sheng, L., et al. (2025). *AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint.* arXiv:2506.07022.
- Han, S., et al. (2024). *WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs.* NeurIPS 2024.
- Röttger, P., et al. (2024). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.* NAACL 2024.
