"""Load, split, format, and verify completion-only masking for flytech/python-codes-25k."""

from typing import Any, Dict, List, Optional, Tuple

from config import (
    SEED,
    SFT_DATASET_NAME,
    SFT_EVAL_SAMPLES,
    SFT_TRAIN_SAMPLES,
    SFT_VAL_SAMPLES,
    SYSTEM_PROMPT,
)


def build_user_message(instruction: str, input_text: str = "") -> str:
    """Combine dataset instruction and optional input into one user message."""
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    return instruction


def format_prompt_completion(
    example: Dict[str, Any],
    tokenizer: Any,
    system_prompt: str = SYSTEM_PROMPT,
) -> Dict[str, str]:
    """Format a row into prompt/completion strings using Qwen2's chat template.

    Keeping prompt and completion as separate columns lets TRL's SFTTrainer
    apply completion_only_loss=True reliably without relying on {% generation %}
    tags in Qwen2's built-in chat template.
    """
    user_content = build_user_message(
        example.get("instruction", ""), example.get("input", "")
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    eos = tokenizer.eos_token or ""
    completion = example.get("output", "").strip() + eos
    return {
        "prompt": prompt,
        "completion": completion,
        "user_query": user_content,
        "reference_output": example.get("output", "").strip(),
    }


def load_sft_splits(
    tokenizer: Any,
    train_size: int = SFT_TRAIN_SAMPLES,
    val_size: int = SFT_VAL_SAMPLES,
    eval_size: int = SFT_EVAL_SAMPLES,
    seed: int = SEED,
    dataset_name: str = SFT_DATASET_NAME,
    system_prompt: str = SYSTEM_PROMPT,
) -> Tuple[Any, Any, Any]:
    """Load flytech/python-codes-25k and return non-overlapping (train, val, eval) splits."""
    from datasets import load_dataset

    if train_size <= 2000:
        raise ValueError(
            f"PDF requires more than 2000 SFT samples, got train_size={train_size}."
        )

    raw_ds = load_dataset(dataset_name, split="train")
    raw_ds = raw_ds.filter(
        lambda row: bool((row.get("instruction") or "").strip())
        and bool((row.get("output") or "").strip())
    )

    total_needed = train_size + val_size + eval_size
    if len(raw_ds) < total_needed:
        raise ValueError(
            f"Dataset only has {len(raw_ds)} valid rows, need {total_needed}."
        )

    shuffled = raw_ds.shuffle(seed=seed)
    train_raw = shuffled.select(range(0, train_size))
    val_raw = shuffled.select(range(train_size, train_size + val_size))
    eval_raw = shuffled.select(
        range(train_size + val_size, train_size + val_size + eval_size)
    )

    def _map_split(ds: Any, keep_eval_fields: bool = False) -> Any:
        mapped = ds.map(
            lambda row: format_prompt_completion(row, tokenizer, system_prompt),
            remove_columns=ds.column_names,
        )
        if not keep_eval_fields:
            mapped = mapped.remove_columns(["user_query", "reference_output"])
        return mapped

    train_ds = _map_split(train_raw, keep_eval_fields=False)
    val_ds = _map_split(val_raw, keep_eval_fields=False)
    eval_ds = _map_split(eval_raw, keep_eval_fields=True)
    return train_ds, val_ds, eval_ds


def verify_prompt_completion_masking(
    prompt_ids: List[int],
    completion_ids: List[int],
) -> Dict[str, Any]:
    """Build labels with -100 on prompt tokens and verify only completion contributes."""
    input_ids = prompt_ids + completion_ids
    labels = ([-100] * len(prompt_ids)) + list(completion_ids)

    masked_count = sum(1 for tok in labels if tok == -100)
    active_count = sum(1 for tok in labels if tok != -100)
    prompt_all_masked = all(tok == -100 for tok in labels[: len(prompt_ids)])
    completion_all_active = all(
        tok != -100 for tok in labels[len(prompt_ids) :]
    )

    assert prompt_all_masked, "Prompt/system tokens must all be masked with -100."
    assert completion_all_active, "Completion tokens must all contribute to loss."
    return {
        "total_tokens": len(input_ids),
        "masked_prompt_tokens": masked_count,
        "active_completion_tokens": active_count,
        "prompt_all_masked": prompt_all_masked,
        "completion_all_active": completion_all_active,
        "labels": labels,
    }


def check_sample_masking(
    sample: Dict[str, str],
    tokenizer: Any,
    max_length: int = 1024,
) -> Dict[str, Any]:
    """Tokenize one formatted example and print proof of completion-only masking."""
    prompt_ids = tokenizer(sample["prompt"], add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(sample["completion"], add_special_tokens=False)[
        "input_ids"
    ]
    # Note if truncation would cut off the completion completely
    if len(prompt_ids) >= max_length:
        raise ValueError(
            f"Prompt alone ({len(prompt_ids)} tokens) >= max_length ({max_length})."
        )
    available_completion = max_length - len(prompt_ids)
    truncated_completion_ids = completion_ids[:available_completion]
    report = verify_prompt_completion_masking(prompt_ids, truncated_completion_ids)

    print("=== Completion-Only Masking Check (Sample) ===")
    print(f"Total tokens (capped at {max_length}): {report['total_tokens']}")
    print(f"Masked prompt/system tokens (-100):   {report['masked_prompt_tokens']}")
    print(f"Active completion tokens (loss > 0):  {report['active_completion_tokens']}")
    print(f"Prompt tail decoded:     {repr(tokenizer.decode(prompt_ids[-8:]))}")
    print(
        f"Completion head decoded: {repr(tokenizer.decode(truncated_completion_ids[:12]))}"
    )
    print(
        f"Completion tail decoded: {repr(tokenizer.decode(truncated_completion_ids[-6:]))}"
    )
    return report


def check_trainer_batch_masking(trainer: Any, tokenizer: Any) -> None:
    """Inspect one real batch from SFTTrainer's dataloader to confirm -100 masking."""
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"][0].tolist()
    input_ids = batch["input_ids"][0].tolist()

    masked = sum(1 for x in labels if x == -100)
    active_indices = [i for i, x in enumerate(labels) if x != -100]
    if not active_indices:
        raise RuntimeError("No active (unmasked) label tokens found in first batch!")
    if masked == 0:
        raise RuntimeError(
            "No masked (-100) tokens found in first batch! Completion-only loss may be disabled."
        )

    first_active = active_indices[0]
    last_active = active_indices[-1]
    print("=== SFTTrainer Dataloader Masking Verification ===")
    print(f"Seq len: {len(input_ids)} | Masked (-100): {masked} | Active: {len(active_indices)}")
    print(f"First active index: {first_active}")
    print(
        "Last masked tokens:  "
        + repr(tokenizer.decode(input_ids[max(0, first_active - 8) : first_active]))
    )
    print(
        "First active tokens: "
        + repr(tokenizer.decode(input_ids[first_active : min(last_active + 1, first_active + 12)]))
    )


def inspect_length_stats(
    dataset: Any,
    tokenizer: Any,
    max_length: int = 1024,
    sample_limit: Optional[int] = 500,
) -> Dict[str, Any]:
    """Print basic prompt + completion token length stats to spot heavy truncation."""
    subset = dataset if sample_limit is None else dataset.select(range(min(sample_limit, len(dataset))))
    lengths = []
    prompt_lengths = []
    for row in subset:
        p_len = len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
        c_len = len(tokenizer(row["completion"], add_special_tokens=False)["input_ids"])
        prompt_lengths.append(p_len)
        lengths.append(p_len + c_len)

    lengths.sort()
    n = len(lengths)
    over_max = sum(1 for x in lengths if x > max_length)
    stats = {
        "checked_rows": n,
        "min_total_tokens": lengths[0],
        "median_total_tokens": lengths[n // 2],
        "p95_total_tokens": lengths[int(0.95 * (n - 1))],
        "max_total_tokens": lengths[-1],
        "pct_over_max_length": round(100.0 * over_max / n, 2),
        "max_prompt_tokens": max(prompt_lengths),
    }
    print(f"=== SFT Length Stats ({n} rows) ===")
    for key, val in stats.items():
        print(f"  {key}: {val}")
    return stats
