"""
Script 02 — Validate, clean, and assemble the dataset.
Loads all raw JSON files, validates schema, deduplicates by question
similarity, assigns IDs, and saves data/MoleculeIQ.jsonl.

Usage:
    python scripts/02_validate_dataset.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

RAW_DIR  = Path("data/raw")
DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "MoleculeIQ.jsonl"

REQUIRED_FIELDS = {"question", "answer", "safety_level", "tags",
                   "molecule", "category", "difficulty"}
VALID_SAFETY    = {"generally_safe", "context_dependent", "avoid", "toxic"}
VALID_DIFFICULTY = {"beginner", "intermediate", "advanced"}
VALID_CATEGORY  = {"food_additive", "cosmetic_ingredient", "household_chemical",
                   "medication", "environmental_chemical", "natural_compound"}
MIN_ANSWER_LEN  = 40
MAX_ANSWER_LEN  = 300
DEDUP_THRESHOLD = 0.85


def load_all_raw() -> list:
    entries = []
    for path in sorted(RAW_DIR.glob("*.json")):
        try:
            batch = json.loads(path.read_text())
            if isinstance(batch, list):
                entries.extend(batch)
        except Exception as e:
            print(f"  [WARN] Could not load {path.name}: {e}")
    return entries


def validate_entry(entry: dict) -> tuple:
    """Returns (is_valid, reason)."""
    missing = REQUIRED_FIELDS - set(entry.keys())
    if missing:
        return False, f"missing fields: {missing}"

    if entry.get("safety_level") not in VALID_SAFETY:
        return False, f"invalid safety_level: {entry.get('safety_level')}"

    if entry.get("difficulty") not in VALID_DIFFICULTY:
        return False, f"invalid difficulty: {entry.get('difficulty')}"

    if entry.get("category") not in VALID_CATEGORY:
        return False, f"invalid category: {entry.get('category')}"

    q_len = len(entry.get("question", "").split())
    if q_len < 3:
        return False, "question too short"

    a_len = len(entry.get("answer", "").split())
    if a_len < MIN_ANSWER_LEN:
        return False, f"answer too short ({a_len} words)"
    if a_len > MAX_ANSWER_LEN:
        return False, f"answer too long ({a_len} words)"

    if not isinstance(entry.get("tags"), list) or len(entry["tags"]) < 2:
        return False, "tags must be a list with at least 2 items"

    return True, ""


def deduplicate(entries: list) -> list:
    """Remove entries with semantic question similarity > DEDUP_THRESHOLD."""
    questions = [e["question"] for e in entries]

    print("  Encoding questions with sentence-transformers (all-MiniLM-L6-v2)...")
    model  = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(questions, batch_size=256, show_progress_bar=False,
                              convert_to_numpy=True)

    keep = []
    dropped = 0
    kept_indices = []

    for i, entry in enumerate(entries):
        if not kept_indices:
            keep.append(entry)
            kept_indices.append(i)
            continue

        sims = cosine_similarity(embeddings[i:i+1], embeddings[kept_indices]).flatten()
        if sims.max() < DEDUP_THRESHOLD:
            keep.append(entry)
            kept_indices.append(i)
        else:
            dropped += 1

    print(f"  Deduplication: kept {len(keep)}, dropped {dropped} duplicates")
    return keep


def assign_ids(entries: list) -> list:
    for i, entry in enumerate(entries):
        entry["id"] = f"moliq_{i+1:05d}"
    return entries


def print_stats(entries: list):
    df = pd.DataFrame(entries)
    print(f"\n  Total entries: {len(df)}")
    print(f"\n  By category:")
    for cat, cnt in df["category"].value_counts().items():
        print(f"    {cat:<25} {cnt}")
    print(f"\n  By difficulty:")
    for diff, cnt in df["difficulty"].value_counts().items():
        print(f"    {diff:<25} {cnt}")
    print(f"\n  By safety_level:")
    for sl, cnt in df["safety_level"].value_counts().items():
        print(f"    {sl:<25} {cnt}")
    avg_len = df["answer"].apply(lambda x: len(x.split())).mean()
    print(f"\n  Average answer length: {avg_len:.0f} words")


def main():
    print("=" * 55)
    print("Step 02 — Validate and Assemble Dataset")
    print("=" * 55)

    print(f"\nLoading raw files from {RAW_DIR}...")
    raw = load_all_raw()
    print(f"  Loaded {len(raw)} raw entries from "
          f"{len(list(RAW_DIR.glob('*.json')))} files")

    print("\nValidating entries...")
    valid, invalid = [], []
    for entry in raw:
        ok, reason = validate_entry(entry)
        if ok:
            valid.append(entry)
        else:
            invalid.append((entry.get("molecule", "?"), reason))

    print(f"  Valid: {len(valid)} | Invalid: {len(invalid)}")
    if invalid[:5]:
        print("  Sample invalid entries:")
        for mol, reason in invalid[:5]:
            print(f"    {mol}: {reason}")

    print("\nDeduplicating by question similarity...")
    clean = deduplicate(valid)

    clean = assign_ids(clean)
    print_stats(clean)

    OUT_FILE.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in clean)
    )
    print(f"\nSaved {len(clean)} entries to {OUT_FILE}")
    print("Run Step 3 to push dataset to HuggingFace.")


if __name__ == "__main__":
    main()
