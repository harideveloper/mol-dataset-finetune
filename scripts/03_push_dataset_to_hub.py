"""
Script 03 — Push MoleculeIQ dataset to HuggingFace Hub.
Creates an 85/15 train/test split and pushes to Hari5115/MoleculeIQ.

Usage:
    python scripts/03_push_dataset_to_hub.py
"""
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from huggingface_hub import login
from sklearn.model_selection import train_test_split

load_dotenv()

DATA_FILE = Path("data/MoleculeIQ.jsonl")
HF_CARDS  = Path("hf_cards")
RANDOM_SEED = 42


def main():
    print("=" * 55)
    print("Step 03 — Push Dataset to HuggingFace Hub")
    print("=" * 55)

    token      = os.getenv("HF_TOKEN")
    hf_username = os.getenv("HF_USERNAME")
    if not token or not hf_username:
        raise RuntimeError("HF_TOKEN and HF_USERNAME must be set in .env")

    login(token=token)
    repo_id = f"{hf_username}/MoleculeIQ"

    print(f"\nLoading {DATA_FILE}...")
    entries = [json.loads(line) for line in DATA_FILE.read_text().splitlines()]
    print(f"  {len(entries)} entries loaded")

    # 85 / 15 split
    train_data, test_data = train_test_split(
        entries, test_size=0.15, random_state=RANDOM_SEED
    )
    print(f"  Train: {len(train_data)} | Test: {len(test_data)}")

    train_ds = Dataset.from_list(train_data)
    test_ds  = Dataset.from_list(test_data)
    ds       = DatasetDict({"train": train_ds, "test": test_ds})

    print(f"\nPushing to {repo_id}...")
    ds.push_to_hub(repo_id, token=token, private=False)
    print(f"  Dataset pushed.")

    # Push dataset card
    card_path = HF_CARDS / "dataset_card.md"
    if card_path.exists():
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
        )
        print("  Dataset card uploaded.")

    print(f"\nDone! View at https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
