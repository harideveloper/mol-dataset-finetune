"""
Script 05 — Evaluate fine-tuned model vs base model.
Reports ROUGE-L, BERTScore F1, and safety level accuracy.
Prints side-by-side comparison on 10 sample questions.

Usage:
    python scripts/05_evaluate_model.py
"""
import os
from pathlib import Path

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
MODEL_DIR = Path("model_output") / "best"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HF_USERNAME = os.getenv("HF_USERNAME", "Hari5115")
DATASET_ID = f"{HF_USERNAME}/MoleculeIQ"

SYSTEM_PROMPT = (
    "You are MoleculeIQ, an expert in molecular and ingredient safety. "
    "Answer questions accurately, explain mechanisms clearly, "
    "and always lead with the conclusion."
)

MAX_NEW_TOKENS = 350
N_SIDE_BY_SIDE = 10


def generate_answer(model, tokenizer, question: str, device: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def compute_metrics(predictions: list, references: list) -> dict:
    import evaluate
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    r_result = rouge.compute(
        predictions=predictions, references=references
    )
    b_result = bertscore.compute(
        predictions=predictions,
        references=references,
        lang="en",
        model_type="distilbert-base-uncased",
        verbose=False,
    )
    return {
        "rouge_l": round(r_result["rougeL"], 4),
        "bertscore_f1": round(
            sum(b_result["f1"]) / len(b_result["f1"]), 4
        ),
    }


def infer_safety_level(text: str) -> str:
    """Heuristic safety level extraction from generated answer text."""
    t = text.lower()
    if any(w in t for w in [
        "toxic", "poisonous", "deadly", "lethal", "highly dangerous"
    ]):
        return "toxic"
    if any(w in t for w in [
        "avoid", "not recommended", "should not", "do not use"
    ]):
        return "avoid"
    if any(w in t for w in [
        "depends", "context", "moderate", "some risk",
        "certain populations"
    ]):
        return "context_dependent"
    return "generally_safe"


def safety_accuracy(predictions: list, labels: list) -> float:
    inferred = [infer_safety_level(p) for p in predictions]
    correct = sum(i == l for i, l in zip(inferred, labels))
    return round(correct / len(labels), 4)


def load_finetuned(device: str):
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model = PeftModel.from_pretrained(base, str(MODEL_DIR))
    model = model.to(device)
    model.eval()
    return model, tokenizer


def load_base(device: str):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    return model, tokenizer


def main():
    print("=" * 55)
    print("Step 05 — Model Evaluation")
    print("=" * 55)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    print("\nLoading test dataset...")
    ds = load_dataset(DATASET_ID)
    test_ds = ds["test"].select(range(min(200, len(ds["test"]))))
    print(f"  Evaluating on {len(test_ds)} test examples")

    questions = test_ds["question"]
    references = test_ds["answer"]
    safety_labels = test_ds["safety_level"]

    print("\nLoading fine-tuned model...")
    ft_model, ft_tokenizer = load_finetuned(device)

    print("Loading base model (for comparison)...")
    base_model, base_tokenizer = load_base(device)

    print("\nGenerating predictions...")
    ft_preds = []
    base_preds = []

    for i, q in enumerate(questions):
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(questions)}")
        ft_preds.append(
            generate_answer(ft_model, ft_tokenizer, q, device)
        )
        base_preds.append(
            generate_answer(base_model, base_tokenizer, q, device)
        )

    print("\nComputing metrics...")
    ft_metrics = compute_metrics(ft_preds, references)
    base_metrics = compute_metrics(base_preds, references)
    ft_safety = safety_accuracy(ft_preds, safety_labels)
    base_safety = safety_accuracy(base_preds, safety_labels)

    header = f"\n  {'Metric':<22} {'Base SmolLM2':>14} {'Fine-tuned':>12}"
    sep = f"  {'-' * 50}"
    print(header)
    print(sep)
    print(
        f"  {'ROUGE-L':<22} "
        f"{base_metrics['rouge_l']:>14.4f} "
        f"{ft_metrics['rouge_l']:>12.4f}"
    )
    print(
        f"  {'BERTScore F1':<22} "
        f"{base_metrics['bertscore_f1']:>14.4f} "
        f"{ft_metrics['bertscore_f1']:>12.4f}"
    )
    print(
        f"  {'Safety Level Acc.':<22} "
        f"{base_safety:>14.4f} "
        f"{ft_safety:>12.4f}"
    )

    # Side-by-side on N_SIDE_BY_SIDE samples
    print(f"\n{'=' * 70}")
    print(f"Side-by-side comparison (first {N_SIDE_BY_SIDE} test questions)")
    print(f"{'=' * 70}")
    for i in range(min(N_SIDE_BY_SIDE, len(questions))):
        print(f"\nQ: {questions[i]}")
        print(f"\nBase:       {base_preds[i][:200]}...")
        print(f"\nFine-tuned: {ft_preds[i][:200]}...")
        print(f"\nReference:  {references[i][:200]}...")
        print("-" * 70)

    # Save report
    lines = [
        "MoleculeIQ — Model Evaluation Report",
        "",
        f"Test examples: {len(questions)}",
        "",
        f"{'Metric':<22} {'Base SmolLM2':>14} {'Fine-tuned':>12}",
        "-" * 50,
        (
            f"{'ROUGE-L':<22} "
            f"{base_metrics['rouge_l']:>14.4f} "
            f"{ft_metrics['rouge_l']:>12.4f}"
        ),
        (
            f"{'BERTScore F1':<22} "
            f"{base_metrics['bertscore_f1']:>14.4f} "
            f"{ft_metrics['bertscore_f1']:>12.4f}"
        ),
        (
            f"{'Safety Level Acc.':<22} "
            f"{base_safety:>14.4f} "
            f"{ft_safety:>12.4f}"
        ),
    ]
    (RESULTS_DIR / "evaluation_report.txt").write_text(
        "\n".join(lines)
    )
    print("\nReport saved to results/evaluation_report.txt")


if __name__ == "__main__":
    main()
