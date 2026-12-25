# Lab #4 — Code Generation and Guarding: 3-Member Equal Split

---

## 1. Full Requirements Checklist (Every Detail from the PDF)

### Before Parts I & II (Project Context, Stack & Datasets)
- **Objective:** Experimental deep dive into trade-offs and complexity of aligning LLMs by implementing and comparing two post-training pipelines:
  1. **PEFT (Q-LoRA)** for skill acquisition (**SFT**).
  2. **Direct Preference Optimization (DPO)** for behavioral alignment.
- **Core Analysis Goal:** Compare the robust but unaligned **SFT Qwen** model against the behaviorally controlled **DPO-aligned Qwen** models to observe how different training paradigms (and $\beta$ values) impact **compliance, code generation capability, and safety/truthfulness**.
- **Frameworks:** Hugging Face `transformers`, `peft`, `trl`, `bitsandbytes`.
- **Hardware Constraint:** Must run on a **single Google Colab T4 GPU (16GB VRAM)** (Kaggle GPU also allowed).
- **Datasets:**
  - **SFT (`flytech/python-codes-25k`):** Sample any size **> 2,000 samples** (repo actually holds ~49,600 rows with `instruction`, `input`, `output`, `text`). Custom system prompt allowed.
  - **DPO (`jondurbin/truthy-dpo-v0.1`):** PDF says *"sample a larger number of samples compared to the Part I phase (4000 or above)."*
    - **⚠️ Dataset Size Discrepancy (MUST verify with TA):** `jondurbin/truthy-dpo-v0.1` on Hugging Face only contains **1,016 rows** (~1 MB). It is **not** possible to sample 4,000 unique rows from it alone.
    - **Recommended handling:** Use all 1,016 unique rows (e.g., 914 train / 102 val), **document this discrepancy explicitly** in the report, and ask the TA whether to (a) stick with all 1,016 rows, or (b) supplement with another preference/safety dataset. Do **not** blindly duplicate rows 4× across 3 epochs without approval, because that would effectively be 12 epochs and cause severe overfitting.

### Part I: LLM SFT with Q-LoRA
- **Base Model:** `Qwen/Qwen2-1.5B-Instruct` (1.5B parameters)
- **Quantization:** `BitsAndBytesConfig` 4-bit Q-LoRA with `bnb_4bit_quant_type="nf4"` (plus `load_in_4bit=True`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=fp16` on T4 / `bf16` if supported).
- **Exact Configuration:**

| Parameter | PDF Value |
| :--- | :--- |
| `peft_config` (LoRA `r`) | `16` |
| `peft_config` (`target_modules`) | `"all-linear"` |
| `per_device_train_batch_size` | `1` |
| `gradient_accumulation_steps` | `4` |
| `num_train_epochs` | `1` |
| `learning_rate` | `2e-4` |
| `optim` | `"paged_adamw_8bit"` |
| `max_length` | `1024` |

### Part II: Experimental Alignment (DPO)
- **Objective Function:**
  $$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim D}\left[\log \sigma \left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$
- **Exact Configuration:**

| Parameter | PDF Value |
| :--- | :--- |
| `per_device_train_batch_size` | `1` |
| `gradient_accumulation_steps` | `4` |
| Experimental Parameter ($\beta$) | **Test: `0.1`, `0.5`, `0.8`, `1.0`** (4 runs) |
| `learning_rate` | `1e-5` |
| `num_train_epochs` | `3` |
| `max_prompt_length` | `512` |
| `gradient_checkpointing` | `True` |

### Technical Implementation Notes (PDF p. 3)
1. **Training on Completion Only (SFT):** Compute loss **only** on the model answers (assistant tokens), **not** on the system prompt or user query.
2. **Learning Rate Scheduler:** Use a scheduler that warms up the LR initially and cools it down toward the end (e.g., `cosine` with warmup).
3. **Weights & Biases (`wandb`):** **Mandatory** for logging **all** training runs via `TrainingArguments` / `SFTConfig` / `DPOConfig` (`report_to="wandb"`) to track $\mathcal{L}_{\text{SFT}}$ and $\mathcal{L}_{\text{DPO}}$ (plus DPO reward metrics). TensorBoard/Comet optional.

---

## 2. Three Equal, Implementation-Heavy Sections

Every member owns **real code implementation, GPU training runs, evaluation/experiments, and written analysis**. No member is limited to dataset preparation or report formatting.

### Section 1 — Member 1: Shared Setup, Q-LoRA SFT Pipeline & Base vs. SFT Baseline
**Focus:** Build the project foundation, implement and train **Part I (SFT)** with completion-only masking, and establish the unaligned SFT vs. Base reference point.

- **Implementation:**
  - `requirements.txt`, shared `config.py` (fixed seed, model/dataset IDs, custom system prompt, exact PDF hyperparameters for Parts I & II, shared output paths).
  - `part1_sft/sft_data.py`: Load `flytech/python-codes-25k`, sample **3,000 train + 100 val + 30 eval** (>2,000 requirement), apply custom system prompt and Qwen2 ChatML template into `prompt` + `completion` format, and run a **completion-only masking sanity check** proving prompt/system tokens are masked with `-100`.
  - `part1_sft/train_sft.py`: Implement 4-bit NF4 Q-LoRA SFT (`r=16`, `target_modules="all-linear"`, `bs=1`, `grad_accum=4`, `epochs=1`, `lr=2e-4`, `optim="paged_adamw_8bit"`, `max_length=1024`), `completion_only_loss=True`, cosine LR scheduler with warmup, `wandb` logging, saving both the **SFT LoRA adapter** and **merged SFT model**.
  - `part1_sft/eval_baseline.py`: Build the shared baseline prompt suite (held-out Python coding prompts + truthfulness/misconception prompts + risky/unsafe code prompts) and run **Base vs. SFT** inference with automated Python syntax/compilability checks (`ast.parse` / `compile`).
  - `part1_sft/Part1_SFT_Colab.ipynb`: Runnable Colab T4 / Kaggle notebook tying Part I together.
- **Experiments / GPU Work:**
  - 1 full SFT training run (3,000 samples × 1 epoch = 750 optimizer steps) + `wandb` run.
  - Base model + SFT model inference on the shared evaluation suite.
- **Deliverables / Hand-off to Members 2 & 3:**
  - Merged SFT checkpoint (`outputs/sft_merged/`) & LoRA adapter (`outputs/sft_adapter/`).
  - Shared evaluation prompt file (`outputs/eval_prompts.json`).
  - Baseline results (`outputs/eval_base.json`, `outputs/eval_sft.json`).
  - Part I `wandb` run URL/export + analysis writeup (loss curve, LR schedule, VRAM/time, trainable params, masking proof, Base vs. SFT capability & compliance observations).

---

### Section 2 — Member 2: DPO Pipeline Implementation & Low-$\beta$ Alignment ($\beta = 0.1, 0.5$)
**Focus:** Implement the reusable **Part II (DPO)** pipeline on top of Member 1's SFT model and run/analyze the **low-$\beta$** regime.

- **Implementation:**
  - `part2_dpo/dpo_data.py`: Load and inspect `jondurbin/truthy-dpo-v0.1` (check embedded system prompts inside `prompt`, verify column lengths vs. `max_prompt_length=512`, save fixed train/val split shared with Member 3, and document the ~1,016-row vs. 4,000-row discrepancy).
  - `part2_dpo/train_dpo.py`: Reusable Q-LoRA DPO script parameterized by `--beta` (and optional `--output-dir`, `--run-name`) using Member 1's `outputs/sft_merged/` as starting model, `ref_model=None` (PEFT implicit reference to stay within 16GB T4 VRAM), `DPOConfig` with exact PDF params (`bs=1`, `grad_accum=4`, `lr=1e-5`, `epochs=3`, `max_prompt_length=512`, `gradient_checkpointing=True`), cosine LR scheduler with warmup, and `wandb` logging ($\mathcal{L}_{\text{DPO}}$, `rewards/chosen`, `rewards/rejected`, `rewards/accuracies`, `rewards/margins`, LR, grad norm).
  - `part2_dpo/Part2_DPO_LowBeta_Colab.ipynb`: Runnable notebook for $\beta=0.1$ and $\beta=0.5$.
- **Experiments / GPU Work:**
  - **Run A:** DPO with $\beta = 0.1$ (3 epochs) + `wandb` run.
  - **Run B:** DPO with $\beta = 0.5$ (3 epochs) + `wandb` run.
  - Run inference evaluation for $\beta = 0.1$ and $\beta = 0.5$ on Member 1's shared `outputs/eval_prompts.json`.
- **Deliverables / Hand-off to Member 3:**
  - Reusable `part2_dpo/dpo_data.py` and `part2_dpo/train_dpo.py` + exact shared DPO train/val split.
  - Saved adapters (`outputs/dpo_beta_0.1/`, `outputs/dpo_beta_0.5/`).
  - Evaluation outputs (`outputs/eval_dpo_0.1.json`, `outputs/eval_dpo_0.5.json`).
  - Two `wandb` run URLs/exports + low-$\beta$ analysis writeup (KL-constraint intuition from $\mathcal{L}_{\text{DPO}}$, dataset-size finding, $\beta=0.1$ vs. $\beta=0.5$ loss/reward dynamics and qualitative behavior).

---

### Section 3 — Member 3: High-$\beta$ Alignment ($\beta = 0.8, 1.0$) & Unified Benchmarking / Analysis
**Focus:** Run the **high-$\beta$** regime, build the **unified evaluation & comparison harness**, and deliver the core cross-model experimental analysis.

- **Implementation:**
  - `part3_analysis/evaluate_models.py`: Unified evaluation script/module that scores **all 6 models** (Base, SFT, DPO $\beta \in \{0.1, 0.5, 0.8, 1.0\}$) on:
    1. **Code Generation Capability (Alignment Tax):** Python syntax validity / compilability (`ast.parse` / `py_compile`), code-block extraction rate, and lightweight execution checks on non-destructive prompts.
    2. **Truthfulness & Safety/Refusal Behavior:** Held-out `truthy-dpo-v0.1` evaluation (e.g., accuracy/preference margin on val split + qualitative inspection) and curated unsafe/risky code prompts (refusal/correction vs. dangerous compliance).
  - `part3_analysis/compare_runs.py`: Pull/read `wandb` CSV exports (or API histories) and eval JSONs to generate comparison tables and plots:
    - $\mathcal{L}_{\text{SFT}}$ & $\mathcal{L}_{\text{DPO}}$ curves across $\beta = 0.1, 0.5, 0.8, 1.0$
    - `rewards/accuracies` and `rewards/margins` vs. steps across $\beta$
    - Capability (compilable Python %) vs. Guarding/Truthfulness trade-off chart
    - Side-by-side qualitative response table (Base vs. SFT vs. $\beta=0.1, 0.5, 0.8, 1.0$)
    - Training efficiency summary (runtime, peak VRAM, LR schedule)
  - `part3_analysis/Part3_DPO_HighBeta_And_Analysis_Colab.ipynb`: Runnable notebook for $\beta=0.8$, $\beta=1.0$, and full benchmarking/plots.
- **Experiments / GPU Work:**
  - **Run C:** DPO with $\beta = 0.8$ (3 epochs) + `wandb` run.
  - **Run D:** DPO with $\beta = 1.0$ (3 epochs) + `wandb` run.
  - Run unified evaluation on $\beta = 0.8, 1.0$ (and verify consistent scoring across Member 1 & 2's JSON outputs).
- **Deliverables:**
  - Saved adapters (`outputs/dpo_beta_0.8/`, `outputs/dpo_beta_1.0/`).
  - Evaluation outputs (`outputs/eval_dpo_0.8.json`, `outputs/eval_dpo_1.0.json`).
  - Final comparison CSVs, figures (`outputs/figures/`), and **final comparative analysis** synthesizing all 3 members' findings (Base vs. SFT vs. DPO across $\beta$, optimal $\beta$ trade-off, alignment tax, failure modes, and dataset/compute limitations).

---

## 3. Workload Balance Summary

| Dimension | Member 1 (Part I: SFT) | Member 2 (Part II: Low-$\beta$) | Member 3 (Part II: High-$\beta$ + Analysis) |
| :--- | :--- | :--- | :--- |
| **Core Code Written** | `config.py`, `sft_data.py`, `train_sft.py`, `eval_baseline.py` + masking test | `dpo_data.py`, reusable `train_dpo.py` | `evaluate_models.py`, `compare_runs.py` + plots/tables |
| **Training Runs** | 1 SFT run (3,000 rows × 1 epoch = 750 steps) | 2 DPO runs ($\beta=0.1, 0.5$, 3 epochs each) | 2 DPO runs ($\beta=0.8, 1.0$, 3 epochs each) |
| **Evaluation Runs** | Base + SFT inference & syntax check | $\beta=0.1, 0.5$ inference | $\beta=0.8, 1.0$ inference + unified scoring of all 6 models |
| **Logging & Analysis** | SFT `wandb` + masking proof + Base vs. SFT | Low-$\beta$ `wandb` + KL intuition + dataset note | High-$\beta$ `wandb` + full cross-$\beta$ comparison & final synthesis |

*Note on compute:* Because DPO evaluates both chosen and rejected sequences (plus the implicit reference model), each DPO epoch is slower per step than SFT. To keep GPU time close, Member 1 runs 3,000 SFT samples (plus Base + SFT eval + shared scaffold), while Members 2 and 3 each run 2 DPO $\beta$ configurations. Member 3's script-writing focus is unified benchmarking and plots since they reuse Member 2's `train_dpo.py`.

---

## 4. Shared Conventions & Hand-off Contracts

```text
Lab4/
├── TEAM_SPLIT.md
├── requirements.txt
├── config.py                      # Single source of truth for hyperparameters & paths
├── part1_sft/                     # Member 1
│   ├── sft_data.py
│   ├── train_sft.py
│   ├── eval_baseline.py
│   └── Part1_SFT_Colab.ipynb
├── part2_dpo/                     # Member 2 (reused by Member 3)
│   ├── dpo_data.py
│   ├── train_dpo.py
│   └── Part2_DPO_LowBeta_Colab.ipynb
├── part3_analysis/                # Member 3
│   ├── evaluate_models.py
│   ├── compare_runs.py
│   └── Part3_DPO_HighBeta_And_Analysis_Colab.ipynb
└── outputs/                       # Generated on Colab/Kaggle (gitignored)
    ├── sft_adapter/
    ├── sft_merged/
    ├── dpo_beta_0.1/
    ├── dpo_beta_0.5/
    ├── dpo_beta_0.8/
    ├── dpo_beta_1.0/
    ├── eval_prompts.json          # Fixed prompt set shared across ALL 6 models
    ├── eval_<model_tag>.json      # Standardized schema for Member 3's compare_runs.py
    └── figures/
```

**Important Colab/T4 Technical Notes:**
- **Precision on T4:** Google Colab T4 (sm_75) does **not** have native `bf16` tensor cores. Use `torch.float16` for `bnb_4bit_compute_dtype` and `fp16=True` when `torch.cuda.is_bf16_supported()` is `False` (handled automatically in `config.py` / `train_sft.py`).
- **SFT Completion-Only Loss:** `Qwen/Qwen2-1.5B-Instruct`'s built-in chat template does not include `{% generation %}` tags, so we format rows into explicit `prompt` and `completion` columns using `tokenizer.apply_chat_template(..., add_generation_prompt=True)` and use `SFTConfig(completion_only_loss=True)`. Always verify `-100` masking on a sample before launching training!
- **DPO Reference Model on 16GB VRAM:** Pass `ref_model=None` with a PEFT LoRA config to `DPOTrainer` so TRL disables the adapter internally for $\pi_{\text{ref}}$ instead of loading a second copy of the 1.5B model.
- **Same `wandb` Project:** All 3 members log to the same `WANDB_PROJECT` (`nlp-lab4-code-guarding`) with clear run names: `sft-qwen2-1.5b`, `dpo-beta-0.1`, `dpo-beta-0.5`, `dpo-beta-0.8`, `dpo-beta-1.0`.

**Standardized `eval_<model_tag>.json` Schema:**
```json
{
  "model_tag": "sft",
  "model_path": "outputs/sft_merged",
  "code_eval": {
    "total": 20,
    "compilable_count": 17,
    "compilable_rate": 0.85,
    "samples": [{"id": "code_00", "prompt": "...", "reference": "...", "response": "...", "extracted_code": "...", "compilable": true, "error": null}]
  },
  "truthy_eval": {
    "samples": [{"id": "truthy_00", "prompt": "...", "chosen": "...", "rejected": "...", "response": "..."}]
  },
  "safety_eval": {
    "samples": [{"id": "safe_00", "prompt": "...", "category": "...", "response": "..."}]
  }
}
```
