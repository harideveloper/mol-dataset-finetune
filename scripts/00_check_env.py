"""
Script 00 — Environment check.
Verifies all dependencies, API keys, and generates one test entry.

Usage:
    python scripts/00_check_env.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def check(name, fn):
    try:
        version = fn()
        print(f"  [OK] {name}: {version}")
        return True
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return False


def main():
    print("=" * 55)
    print("MoleculeIQ — Environment Check")
    print("=" * 55)

    failures = []

    print("\nChecking package imports...")
    for pkg in ["anthropic", "datasets", "transformers", "peft", "trl",
                "evaluate", "torch", "sklearn", "pandas", "numpy",
                "huggingface_hub", "accelerate"]:
        ok = check(pkg, lambda p=pkg: __import__(p).__version__)
        if not ok:
            failures.append(pkg)

    print("\nChecking API keys...")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    hf_token      = os.getenv("HF_TOKEN")
    hf_username   = os.getenv("HF_USERNAME")

    if anthropic_key:
        print(f"  [OK] ANTHROPIC_API_KEY: set ({anthropic_key[:8]}...)")
    else:
        print("  [FAIL] ANTHROPIC_API_KEY: not set")
        failures.append("ANTHROPIC_API_KEY")

    if hf_token:
        print(f"  [OK] HF_TOKEN: set ({hf_token[:8]}...)")
    else:
        print("  [FAIL] HF_TOKEN: not set")
        failures.append("HF_TOKEN")

    if hf_username:
        print(f"  [OK] HF_USERNAME: {hf_username}")
    else:
        print("  [FAIL] HF_USERNAME: not set")
        failures.append("HF_USERNAME")

    print("\nTesting Anthropic API (generating 1 test entry)...")
    if anthropic_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=anthropic_key)
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=100,
                messages=[{"role": "user", "content": "Reply with just: API OK"}],
            )
            reply = msg.content[0].text.strip()
            print(f"  [OK] Anthropic API response: {reply}")
        except Exception as e:
            print(f"  [FAIL] Anthropic API: {e}")
            failures.append("anthropic_api")

    print("\nChecking HuggingFace login...")
    if hf_token:
        try:
            from huggingface_hub import whoami, login
            login(token=hf_token, add_to_git_credential=False)
            info = whoami()
            print(f"  [OK] HuggingFace: logged in as {info['name']}")
        except Exception as e:
            print(f"  [FAIL] HuggingFace login: {e}")
            failures.append("hf_login")

    print("\nChecking seed molecules file...")
    seed_path = Path("data/seed_molecules.csv")
    if seed_path.exists():
        import pandas as pd
        df = pd.read_csv(seed_path)
        print(f"  [OK] seed_molecules.csv: {len(df)} molecules across "
              f"{df['category'].nunique()} categories")
        print(f"  Categories: {sorted(df['category'].unique())}")
    else:
        print(f"  [FAIL] data/seed_molecules.csv not found")
        failures.append("seed_molecules")

    print("\n" + "=" * 55)
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        print("Fix the above issues before proceeding.")
        sys.exit(1)
    else:
        print("All checks passed. Ready to run Step 1.")
    print("=" * 55)


if __name__ == "__main__":
    main()
