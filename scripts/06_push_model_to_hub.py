"""
Script 06 — Merge LoRA weights and push model to HuggingFace Hub.
Merges adapter into base model weights, then pushes the full model
to Hari5115/MoleculeIQ-SmolLM2-360M.

Usage:
    python scripts/06_push_model_to_hub.py
"""
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi, login
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
MODEL_DIR = Path("model_output") / "best"
HF_CARDS = Path("hf_cards")


def main():
    print("=" * 55)
    print("Step 06 — Push Model to HuggingFace Hub")
    print("=" * 55)

    token = os.getenv("HF_TOKEN")
    hf_username = os.getenv("HF_USERNAME")
    if not token or not hf_username:
        raise RuntimeError("HF_TOKEN and HF_USERNAME must be set in .env")

    login(token=token)
    repo_id = f"{hf_username}/MoleculeIQ-SmolLM2-360M"

    print(f"\nLoading base model: {BASE_MODEL}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    print(f"Loading LoRA adapter from {MODEL_DIR}...")
    peft_model = PeftModel.from_pretrained(base_model, str(MODEL_DIR))

    print("Merging LoRA weights into base model...")
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    print("  Merge complete.")

    print(f"\nPushing to {repo_id}...")
    merged_model.push_to_hub(repo_id, token=token, private=False)
    tokenizer.push_to_hub(repo_id, token=token, private=False)
    print("  Model and tokenizer pushed.")

    api = HfApi()
    card_path = HF_CARDS / "model_card.md"
    if card_path.exists():
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            token=token,
        )
        print("  Model card uploaded.")

    print(f"\nDone! View at https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
