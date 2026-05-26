"""
Script 04 — Fine-tune SmolLM2-360M-Instruct on MoleculeIQ with LoRA.
Uses SFTTrainer from trl. Trains on CPU (slow) or GPU if available.

For faster training, run on Google Colab T4 (free) or Kaggle Free Computes:
    !python scripts/04_finetune_model.py

Usage:
    python scripts/04_finetune_model.py
"""
import inspect
import os
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

load_dotenv()

BASE_MODEL  = "HuggingFaceTB/SmolLM2-360M-Instruct"
MODEL_DIR   = Path("model_output")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

HF_USERNAME = os.getenv("HF_USERNAME", "Hari5115")
DATASET_ID  = f"{HF_USERNAME}/MoleculeIQ"

SYSTEM_PROMPT = (
    "You are MoleculeIQ, an expert in molecular and ingredient safety. "
    "Answer questions accurately, explain mechanisms clearly, "
    "and always lead with the conclusion."
)

LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

MAX_SEQ_LEN = 768

TRAINING_ARGS = SFTConfig(
    output_dir=str(MODEL_DIR / "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=8,       # effective batch = 32
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=50,
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=torch.cuda.is_available(),      # use fp16 only on GPU
    bf16=False,
    report_to="none",
    dataloader_num_workers=0,
)


def format_example(example: dict, tokenizer) -> dict:
    """Format a single dataset entry as a ChatML string."""
    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def main():
    print("=" * 55)
    print("Step 04 — Fine-tune SmolLM2-360M-Instruct")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cpu":
        print("  Note: CPU training is slow. Consider using Google Colab T4.")

    # Load tokenizer and model
    print(f"\nLoading base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"   # required for training; SmolLM2 defaults to left

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32 if device == "cpu" else torch.float16,
        device_map="auto" if device == "cuda" else None,
    )
    model.config.use_cache = False

    # Apply LoRA
    print("Applying LoRA adapters...")
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    # Load dataset
    print(f"\nLoading dataset: {DATASET_ID}")
    ds = load_dataset(DATASET_ID)
    train_ds = ds["train"]
    eval_ds  = ds["test"]
    print(f"  Train: {len(train_ds)} | Eval: {len(eval_ds)}")

    # Format as ChatML text field
    train_ds = train_ds.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=train_ds.column_names,
    )
    eval_ds = eval_ds.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=eval_ds.column_names,
    )

    # Check truncation rate so we know if MAX_SEQ_LEN is too tight
    lengths = [
        len(tokenizer(ex["text"], truncation=False)["input_ids"])
        for ex in train_ds.select(range(min(500, len(train_ds))))
    ]
    truncated = sum(1 for l in lengths if l > MAX_SEQ_LEN)
    print(f"\n  Sequence length check (sample 500):")
    print(f"    Max: {max(lengths)} | Mean: {sum(lengths)//len(lengths)} | "
          f"Truncated at {MAX_SEQ_LEN}: {truncated}/{len(lengths)} "
          f"({100*truncated//len(lengths)}%)")

    # Handle trl API change: processing_class (>=0.12) vs tokenizer (<0.12)
    tok_key = (
        "processing_class"
        if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters
        else "tokenizer"
    )

    # Train
    sft_kwargs = {"dataset_text_field": "text"}
    if "dataset_text_field" not in inspect.signature(SFTTrainer.__init__).parameters:
        sft_kwargs = {}   # newer trl infers it from the "text" column automatically

    trainer = SFTTrainer(
        model=model,
        args=TRAINING_ARGS,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        **{tok_key: tokenizer},
        **sft_kwargs,
    )

    print("\nStarting training...")
    trainer.train()

    # Save best checkpoint
    best_path = MODEL_DIR / "best"
    trainer.save_model(str(best_path))
    tokenizer.save_pretrained(str(best_path))
    print(f"\nBest model saved to {best_path}")
    print("Run Step 5 to evaluate the fine-tuned model.")


if __name__ == "__main__":
    main()
