"""Part I: Q-LoRA Supervised Fine-Tuning (SFT) for Qwen2-1.5B-Instruct."""

import argparse
import inspect
import json
import math
import os
import time
from typing import Any, Dict

from config import (
    BASE_MODEL_NAME,
    OUTPUT_DIR,
    QUANT_CONFIG,
    SEED,
    SFT_ADAPTER_DIR,
    SFT_CONFIG,
    SFT_EVAL_SAMPLES,
    SFT_MERGED_DIR,
    SFT_TRAIN_SAMPLES,
    SFT_VAL_SAMPLES,
    WANDB_PROJECT,
)
from part1_sft.sft_data import (
    check_sample_masking,
    check_trainer_batch_masking,
    inspect_length_stats,
    load_sft_splits,
)


def get_compute_dtype() -> Any:
    """Use fp16 on Colab T4 (no native bf16), bf16 when hardware supports it."""
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


def count_trainable_params(model: Any) -> Dict[str, Any]:
    """Return trainable, total, and percentage of trainable parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / total if total > 0 else 0.0
    return {"trainable": trainable, "total": total, "percent": round(pct, 4)}


def build_bnb_config(compute_dtype: Any) -> Any:
    """Create 4-bit NF4 BitsAndBytesConfig as specified in the lab PDF."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=QUANT_CONFIG["load_in_4bit"],
        bnb_4bit_quant_type=QUANT_CONFIG["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=QUANT_CONFIG["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )


def merge_and_save_sft(
    base_model_name: str,
    adapter_dir: str,
    merged_dir: str,
    tokenizer: Any,
) -> None:
    """Reload base model in fp16, merge SFT LoRA adapter, and save cleanly for DPO."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    os.makedirs(merged_dir, exist_ok=True)
    print(f"Merging adapter from {adapter_dir} into {base_model_name} (fp16)...")
    base_fp16 = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    merged = PeftModel.from_pretrained(base_fp16, adapter_dir)
    merged = merged.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"Saved merged SFT model to {merged_dir}")

    del merged, base_fp16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_sft(
    train_size: int = SFT_TRAIN_SAMPLES,
    val_size: int = SFT_VAL_SAMPLES,
    eval_size: int = SFT_EVAL_SAMPLES,
    output_dir: str = OUTPUT_DIR,
    adapter_dir: str = SFT_ADAPTER_DIR,
    merged_dir: str = SFT_MERGED_DIR,
    run_name: str = "sft-qwen2-1.5b",
    no_merge: bool = False,
    use_wandb: bool = True,
) -> Dict[str, Any]:
    """Run full Part I Q-LoRA SFT training with completion-only loss and wandb logging."""
    import torch
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    os.makedirs(output_dir, exist_ok=True)
    set_seed(SEED)
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)

    compute_dtype = get_compute_dtype()
    use_bf16 = compute_dtype == torch.bfloat16
    print(f"Base model: {BASE_MODEL_NAME}")
    print(f"Compute dtype: {compute_dtype} (bf16={use_bf16}, fp16={not use_bf16})")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"eos_token={repr(tokenizer.eos_token)} | pad_token={repr(tokenizer.pad_token)}")

    # 2. Dataset (flytech/python-codes-25k, >2000 samples)
    train_ds, val_ds, _ = load_sft_splits(
        tokenizer=tokenizer,
        train_size=train_size,
        val_size=val_size,
        eval_size=eval_size,
        seed=SEED,
    )
    print(f"Loaded SFT splits -> train: {len(train_ds)}, val: {len(val_ds)}")
    length_stats = inspect_length_stats(
        train_ds, tokenizer, max_length=SFT_CONFIG["max_length"], sample_limit=500
    )
    mask_check = check_sample_masking(
        train_ds[0], tokenizer, max_length=SFT_CONFIG["max_length"]
    )

    # 3. Quantized 4-bit NF4 base model
    bnb_config = build_bnb_config(compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # 4. LoRA configuration (exact PDF params: r=16, target_modules="all-linear")
    peft_config = LoraConfig(
        r=SFT_CONFIG["lora_r"],
        lora_alpha=SFT_CONFIG["lora_alpha"],
        lora_dropout=SFT_CONFIG["lora_dropout"],
        target_modules=SFT_CONFIG["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Compute explicit warmup_steps so it stays compatible across transformers versions
    eff_batch = (
        SFT_CONFIG["per_device_train_batch_size"]
        * SFT_CONFIG["gradient_accumulation_steps"]
    )
    total_steps = math.ceil(len(train_ds) / eff_batch) * SFT_CONFIG["num_train_epochs"]
    warmup_steps = max(1, int(total_steps * SFT_CONFIG["warmup_ratio"]))
    print(f"Effective batch size: {eff_batch} | Total steps: {total_steps} | Warmup steps: {warmup_steps}")

    # 5. SFTConfig (exact PDF params + completion_only_loss + cosine LR + wandb)
    sft_kwargs = {
        "output_dir": os.path.join(output_dir, "sft_checkpoints"),
        "per_device_train_batch_size": SFT_CONFIG["per_device_train_batch_size"],
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": SFT_CONFIG["gradient_accumulation_steps"],
        "num_train_epochs": SFT_CONFIG["num_train_epochs"],
        "learning_rate": SFT_CONFIG["learning_rate"],
        "optim": SFT_CONFIG["optim"],
        "max_length": SFT_CONFIG["max_length"],
        "completion_only_loss": True,
        "lr_scheduler_type": SFT_CONFIG["lr_scheduler_type"],
        "warmup_steps": warmup_steps,
        "logging_steps": SFT_CONFIG["logging_steps"],
        "eval_strategy": "steps",
        "eval_steps": SFT_CONFIG["eval_steps"],
        "save_strategy": "steps",
        "save_steps": SFT_CONFIG["save_steps"],
        "save_total_limit": 2,
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "wandb" if use_wandb else "none",
        "run_name": run_name,
        "seed": SEED,
        "packing": False,
    }
    # Keep compatibility if older TRL uses evaluation_strategy instead of eval_strategy
    supported_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    if "eval_strategy" not in supported_params and "evaluation_strategy" in supported_params:
        sft_kwargs["evaluation_strategy"] = sft_kwargs.pop("eval_strategy")
    if "max_length" not in supported_params and "max_seq_length" in supported_params:
        sft_kwargs["max_seq_length"] = sft_kwargs.pop("max_length")
    training_args = SFTConfig(**sft_kwargs)

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    param_stats = count_trainable_params(trainer.model)
    print(
        f"Trainable params: {param_stats['trainable']:,} / {param_stats['total']:,} "
        f"({param_stats['percent']}%)"
    )

    # Confirm actual TRL dataloader applies -100 masking to prompt/system tokens
    check_trainer_batch_masking(trainer, tokenizer)

    # 7. Train & record metrics
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()
    train_result = trainer.train()
    elapsed_sec = round(time.time() - start_time, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    eval_metrics = trainer.evaluate()
    print(f"Training finished in {elapsed_sec}s | Peak VRAM: {peak_vram_gb} GB")
    print(f"Train metrics: {train_result.metrics}")
    print(f"Eval metrics:  {eval_metrics}")

    # 8. Save LoRA adapter + tokenizer
    os.makedirs(adapter_dir, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved SFT LoRA adapter to {adapter_dir}")

    summary = {
        "model": BASE_MODEL_NAME,
        "run_name": run_name,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "compute_dtype": str(compute_dtype),
        "elapsed_seconds": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "trainable_params": param_stats,
        "length_stats": length_stats,
        "mask_check_sample": {
            "total_tokens": mask_check["total_tokens"],
            "masked_prompt_tokens": mask_check["masked_prompt_tokens"],
            "active_completion_tokens": mask_check["active_completion_tokens"],
        },
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "sft_config": SFT_CONFIG,
    }
    summary_path = os.path.join(output_dir, "sft_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved SFT summary to {summary_path}")

    # Free quantized training model before reloading fp16 to merge
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if use_wandb:
        try:
            import wandb

            if wandb.run is not None:
                wandb.finish()
        except Exception:
            pass

    if not no_merge:
        merge_and_save_sft(BASE_MODEL_NAME, adapter_dir, merged_dir, tokenizer)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Part I: Q-LoRA SFT training")
    parser.add_argument("--train-size", type=int, default=SFT_TRAIN_SAMPLES)
    parser.add_argument("--val-size", type=int, default=SFT_VAL_SAMPLES)
    parser.add_argument("--eval-size", type=int, default=SFT_EVAL_SAMPLES)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--adapter-dir", type=str, default=SFT_ADAPTER_DIR)
    parser.add_argument("--merged-dir", type=str, default=SFT_MERGED_DIR)
    parser.add_argument("--run-name", type=str, default="sft-qwen2-1.5b")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    run_sft(
        train_size=args.train_size,
        val_size=args.val_size,
        eval_size=args.eval_size,
        output_dir=args.output_dir,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        run_name=args.run_name,
        no_merge=args.no_merge,
        use_wandb=not args.no_wandb,
    )


if __name__ == "__main__":
    main()
