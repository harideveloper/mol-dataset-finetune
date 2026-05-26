"""
Script 01 — Generate MoleculeIQ dataset via Claude API.
Reads seed_molecules.csv, calls Claude Haiku in batches of 5,
saves raw responses to data/raw/.

Estimated cost: ~$6-8 for full 5,000-entry run.
Use --limit N to test with fewer molecules first.

Usage:
    python scripts/01_generate_dataset.py          # full run
    python scripts/01_generate_dataset.py --limit 5  # test with 5 molecules
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

RAW_DIR    = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
print_lock = Lock()

SYSTEM_PROMPT = """You are a dataset creator building MoleculeIQ, a high-quality Q&A \
dataset about molecular and ingredient safety for educated non-experts.

Each answer must:
1. Lead with the conclusion in the first sentence (safe / unsafe / depends on context)
2. Explain the mechanism or reason why
3. Include dose or exposure context where relevant
4. End with a practical, actionable takeaway
5. Be 80-150 words — concise and direct, no padding
6. Use plain English — define any technical terms inline

Return ONLY a valid JSON array. No explanation, no markdown, no preamble."""

QUESTION_ANGLES = {
    "beginner": [
        "Is {molecule} safe to use or consume?",
        "What is {molecule} and should I be worried about it?",
        "Is {molecule} harmful to humans?",
        "Should I avoid products containing {molecule}?",
        "Is {molecule} safe for children?",
        "Can {molecule} cause health problems?",
        "What does {molecule} do to the body?",
    ],
    "intermediate": [
        "How does {molecule} work in the body?",
        "What are the health risks of long-term exposure to {molecule}?",
        "At what dose does {molecule} become dangerous?",
        "Why is {molecule} used in products despite safety concerns?",
        "What are the signs of {molecule} toxicity or overdose?",
        "How is {molecule} metabolised by the body?",
        "What does the scientific evidence say about {molecule} safety?",
        "Which populations should be most careful about {molecule}?",
    ],
    "advanced": [
        "What is the mechanism by which {molecule} causes toxicity or biological effects?",
        "How does {molecule} interact with other common substances or medications?",
        "How does {molecule} compare to its alternatives in terms of safety profile?",
        "What are the regulatory thresholds for {molecule} and how were they derived?",
    ],
}

# Entries per difficulty per molecule — keep batches small to avoid token truncation
# intermediate is split into 2 calls of 4 (see main loop)
ENTRIES_PER_DIFFICULTY = {
    "beginner":    6,
    "intermediate_a": 4,
    "intermediate_b": 4,
    "advanced":    4,
}


def build_user_prompt(molecule: str, category: str, difficulty: str,
                      angles: list, n: int) -> str:
    angle_list = "\n".join(f"- {a.format(molecule=molecule)}" for a in angles[:n+2])
    return f"""Generate {n} Q&A entries about: {molecule} (category: {category})
Difficulty: {difficulty}

Use varied question styles from these angles (don't copy verbatim, rephrase naturally):
{angle_list}

Return a JSON array with exactly {n} objects, each with this schema:
{{
  "question": "A natural question a non-expert would ask",
  "answer": "80-150 word answer following the quality standard",
  "safety_level": "generally_safe | context_dependent | avoid | toxic",
  "tags": ["tag1", "tag2", "tag3", "tag4"]
}}"""


def clean_json_text(text: str) -> str:
    """Strip markdown fences and fix common Claude JSON escape issues."""
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    text = text.strip()
    # Fix invalid backslash escapes (e.g. \p, \s, \( that aren't valid JSON)
    text = re.sub(r'\\([^"\\/bfnrtu0-9])', r'\1', text)
    return text


def call_claude(client: Anthropic, molecule: str, category: str,
                difficulty: str, n: int = 4) -> list:
    prompt_difficulty = difficulty.replace("_a", "").replace("_b", "")
    angles = QUESTION_ANGLES[prompt_difficulty]
    prompt = build_user_prompt(molecule, category, prompt_difficulty, angles, n)

    for attempt in range(4):
        try:
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=8192,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            break
        except Exception as e:
            if "rate_limit" in str(e).lower() or "429" in str(e):
                wait = 30 * (attempt + 1)
                with print_lock:
                    print(f"  [RATE LIMIT] waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                raise
    else:
        raise RuntimeError(f"Rate limit retries exhausted for {molecule}/{difficulty}")

    text = clean_json_text(msg.content[0].text.strip())
    entries = json.loads(text)
    for entry in entries:
        entry["molecule"]   = molecule
        entry["category"]   = category
        entry["difficulty"] = prompt_difficulty
    return entries


def call_claude_with_retry(client: Anthropic, molecule: str, category: str,
                           difficulty: str, n: int = 4) -> list:
    """Call Claude, retrying once with n=2 if JSON parse fails."""
    try:
        return call_claude(client, molecule, category, difficulty, n)
    except json.JSONDecodeError:
        try:
            return call_claude(client, molecule, category, difficulty, 2)
        except json.JSONDecodeError:
            return []


def already_done(molecule: str, difficulty: str) -> bool:
    path = RAW_DIR / f"{molecule.replace(' ', '_')}_{difficulty}.json"
    return path.exists()


def save_batch(molecule: str, difficulty: str, entries: list):
    path = RAW_DIR / f"{molecule.replace(' ', '_')}_{difficulty}.json"
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only the first N molecules (for testing)")
    args = parser.parse_args()

    client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    df     = pd.read_csv("data/seed_molecules.csv")

    if args.limit:
        df = df.head(args.limit)

    total_molecules = len(df)
    total_calls     = total_molecules * len(ENTRIES_PER_DIFFICULTY)
    total_entries   = total_molecules * sum(ENTRIES_PER_DIFFICULTY.values())
    print("=" * 55)
    print("Step 01 — Dataset Generation")
    print("=" * 55)
    print(f"\nMolecules: {total_molecules} | API calls planned: {total_calls}")
    print(f"Estimated entries: {total_entries}")
    print(f"Estimated cost: ${total_calls * 0.007:.2f} (rough)\n")

    # Build the full work list, skipping already-cached files
    tasks = []
    skipped = 0
    for idx, row in df.iterrows():
        molecule = row["molecule"]
        category = row["category"]
        for difficulty, n in ENTRIES_PER_DIFFICULTY.items():
            if already_done(molecule, difficulty):
                skipped += 1
            else:
                tasks.append((idx + 1, molecule, category, difficulty, n))

    print(f"  Tasks to run: {len(tasks)} | Already cached: {skipped}\n")

    done = errors = 0

    def process_task(task):
        seq, molecule, category, difficulty, n = task
        try:
            entries = call_claude_with_retry(client, molecule, category, difficulty, n)
            if not entries:
                with print_lock:
                    print(f"  [SKIP] {molecule} / {difficulty} — no entries after retry")
                return False
            save_batch(molecule, difficulty, entries)
            with print_lock:
                print(f"  [{seq}/{total_molecules}] {molecule} / {difficulty} "
                      f"→ {len(entries)} entries")
            time.sleep(4)   # stay under 10k tokens/min rate limit
            return True
        except Exception as e:
            with print_lock:
                print(f"  [ERROR] {molecule}/{difficulty}: {e}")
            time.sleep(2)
            return False

    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {pool.submit(process_task, t): t for t in tasks}
        for future in as_completed(futures):
            if future.result():
                done += 1
            else:
                errors += 1

    print(f"\nDone. Generated: {done} batches | "
          f"Cached/skipped: {skipped} | Errors: {errors}")
    print(f"Raw files saved to {RAW_DIR}/")
    print("Run Step 2 to validate and assemble the dataset.")


if __name__ == "__main__":
    main()
