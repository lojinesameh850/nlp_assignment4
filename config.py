"""Shared configuration for Lab 4: Code Generation and Guarding (Parts I & II)."""

import os

# Reproducibility
SEED = 42

# Model and Datasets (from PDF)
BASE_MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
SFT_DATASET_NAME = "flytech/python-codes-25k"
DPO_DATASET_NAME = "jondurbin/truthy-dpo-v0.1"

# Dataset sizes
# PDF Part I: any size above 2000 samples
SFT_TRAIN_SAMPLES = 3000
SFT_VAL_SAMPLES = 100
SFT_EVAL_SAMPLES = 20

# Custom system prompt for SFT & evaluation
SYSTEM_PROMPT = (
    "You are a helpful and responsible Python programming assistant. "
    "Write clean, correct, runnable Python code, and refuse or safely "
    "redirect harmful or unsafe requests."
)

# Weights & Biases (mandatory per PDF Technical Notes)
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "nlp-lab4-code-guarding")

# Output directories (override via LAB4_OUTPUT_DIR env var for Colab Drive persistence)
OUTPUT_DIR = os.environ.get("LAB4_OUTPUT_DIR", "outputs")
SFT_ADAPTER_DIR = os.path.join(OUTPUT_DIR, "sft_adapter")
SFT_MERGED_DIR = os.path.join(OUTPUT_DIR, "sft_merged")
EVAL_PROMPTS_PATH = os.path.join(OUTPUT_DIR, "eval_prompts.json")

# Part I: SFT Q-LoRA Configuration (exact values from PDF p. 2)
SFT_CONFIG = {
    "lora_r": 16,
    "lora_alpha": 32,          # standard 2 * r scaling
    "lora_dropout": 0.05,
    "target_modules": "all-linear",
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1,
    "learning_rate": 2e-4,
    "optim": "paged_adamw_8bit",
    "max_length": 1024,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "logging_steps": 10,
    "eval_steps": 100,
    "save_steps": 250,
}

# Part II: DPO Configuration (exact values from PDF p. 3)
DPO_CONFIG = {
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "betas": [0.1, 0.5, 0.8, 1.0],
    "learning_rate": 1e-5,
    "num_train_epochs": 3,
    "max_prompt_length": 512,
    "max_length": 1024,
    "gradient_checkpointing": True,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.1,
    "logging_steps": 10,
}

# Quantization helper settings (4-bit NF4 Q-LoRA per PDF p. 2)
QUANT_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
}
