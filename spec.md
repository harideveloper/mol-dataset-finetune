# MoleculeIQ — Synthetic Dataset + LLM Fine-tune Spec

## Summary

Build a high-quality synthetic Q&A dataset about molecular and ingredient safety,
then fine-tune SmolLM2-360M-Instruct on it. The result is a small, fast, deployable
model that can answer everyday questions about chemicals, food ingredients, cosmetics,
medications, and household compounds — accurately and in plain English.

Two artefacts pushed to HuggingFace:
- `Hari5115/MoleculeIQ` — the dataset
- `Hari5115/MoleculeIQ-SmolLM2-360M` — the fine-tuned model

---

## Why this exists

Large LLMs (Claude, GPT-4) can answer these questions well but cost money per query,
require internet, and cannot be embedded in apps. A fine-tuned SmolLM2-360M:
- Runs locally on CPU in milliseconds
- Costs nothing at inference time
- Can be bundled into a mobile or desktop app
- Is consistent and controllable within its domain

The dataset itself is a standalone contribution — clean, structured, well-documented
ingredient safety Q&A does not exist on HuggingFace.

---

## Dataset: MoleculeIQ

### Schema

Each entry is a JSON object:

```json
{
  "id": "moliq_0001",
  "question": "Is aspartame safe to consume daily?",
  "answer": "At typical dietary levels, yes. Aspartame breaks down into ...",
  "category": "food_additive",
  "molecule": "aspartame",
  "safety_level": "generally_safe",
  "difficulty": "beginner",
  "tags": ["sweetener", "food", "phenylketonuria", "E951"]
}
```

### Fields

| Field | Type | Description |
|-------|------|-------------|
| id | string | Unique identifier, format `moliq_XXXX` |
| question | string | Natural language question a non-expert would ask |
| answer | string | 150–300 word answer: direct conclusion first, mechanism, context, actionable takeaway |
| category | string | One of 6 categories (see below) |
| molecule | string | Common name of the primary compound |
| safety_level | string | `generally_safe` / `context_dependent` / `avoid` / `toxic` |
| difficulty | string | `beginner` / `intermediate` / `advanced` |
| tags | list[str] | 3–6 relevant keywords |

### Categories

| Category | Examples | Target count |
|----------|----------|-------------|
| food_additive | aspartame, MSG, sodium nitrite, carrageenan, tartrazine | 1,000 |
| cosmetic_ingredient | parabens, SLS, retinol, niacinamide, titanium dioxide | 900 |
| household_chemical | bleach, ammonia, acetone, hydrogen peroxide, drain cleaner | 800 |
| medication | aspirin, ibuprofen, paracetamol, antihistamines, antacids | 800 |
| environmental_chemical | BPA, phthalates, PFAS, atrazine, lead | 750 |
| natural_compound | caffeine, ethanol, capsaicin, curcumin, nicotine, tannins | 750 |

**Total target: ~5,000 entries**

### Difficulty breakdown

| Difficulty | Question style | Example |
|------------|---------------|---------|
| beginner | Is X safe? What is X? | "Is MSG harmful?" |
| intermediate | How does X work? Why is X dangerous? | "How do parabens affect hormones?" |
| advanced | Compare X vs Y / What happens if X + Y | "What's the difference between BPA and BPS safety profiles?" |

Ratio: 40% beginner / 40% intermediate / 20% advanced

### Answer quality standard

Every answer must:
1. **Lead with the conclusion** — yes/no/it depends, stated in the first sentence
2. **Explain the mechanism** — why, not just what
3. **Give dose/context** — "at normal levels" vs "at high doses"
4. **End with an actionable takeaway** — what should the reader actually do/know
5. **Avoid jargon without explanation** — if a technical term is used, define it inline
6. **No alarmism, no false reassurance** — be accurate, not comforting

---

## Generation pipeline

### Tool
Anthropic Claude API (`claude-haiku-4-5-20251001`) — fast and cheap for bulk generation.
Each API call generates a batch of 5 Q&A entries for a given molecule + category + difficulty.

### Prompt strategy

System prompt sets the role, format, and quality bar.
User prompt specifies: molecule name, category, difficulty level, and number of entries.
Response is parsed as JSON array.

### Molecule list
~300 seed molecules across all 6 categories, sourced from:
- FDA GRAS (Generally Recognized as Safe) list — food additives
- EU Cosmetics Regulation Annex — cosmetic ingredients
- Common household product ingredient lists
- WHO Essential Medicines List — medications
- EPA priority chemicals — environmental

### Deduplication + validation
After generation:
- Remove entries where question similarity > 0.85 (cosine on TF-IDF)
- Validate JSON schema (all required fields present)
- Flag answers under 100 words or over 500 words
- Manual spot-check of 50 random entries for factual accuracy

---

## Model: MoleculeIQ-SmolLM2-360M

### Base model
`HuggingFaceTB/SmolLM2-360M-Instruct`

Reasons:
- Already instruction-tuned — we start from a model that knows how to follow instructions
- 360M parameters — trains on CPU in reasonable time, runs inference in <100ms
- HuggingFace's own model family — gets visibility in the HF ecosystem
- MIT license — no restrictions on use or distribution

### Fine-tuning method
LoRA (Low-Rank Adaptation) via the `peft` library

| Hyperparameter | Value |
|---------------|-------|
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, v_proj |
| Learning rate | 2e-4 |
| Batch size | 4 |
| Gradient accumulation | 8 (effective batch = 32) |
| Epochs | 3 |
| Max sequence length | 512 |
| Optimizer | AdamW |
| LR scheduler | cosine |

### Input format (ChatML)

```
<|im_start|>system
You are MoleculeIQ, an expert in molecular and ingredient safety. Answer questions
accurately, explain mechanisms clearly, and always lead with the conclusion.
<|im_end|>
<|im_start|>user
Is aspartame safe to consume daily?
<|im_end|>
<|im_start|>assistant
At typical dietary levels, yes. Aspartame...
<|im_end|>
```

### Evaluation

| Metric | What it measures |
|--------|-----------------|
| Train / val loss | Overfitting check |
| ROUGE-L | N-gram overlap with reference answers |
| BERTScore F1 | Semantic similarity to reference answers |
| Side-by-side | Base SmolLM2 vs fine-tuned on 20 held-out questions |

Target: BERTScore F1 > 0.80, ROUGE-L > 0.35 on held-out test set.

---

## HuggingFace targets

| Artefact | HF path |
|---------|---------|
| Dataset | `Hari5115/MoleculeIQ` |
| Fine-tuned model | `Hari5115/MoleculeIQ-SmolLM2-360M` |
| Gradio demo (optional) | `Hari5115/MoleculeIQ-demo` |

---

## Tech stack

| Package | Purpose |
|---------|---------|
| `anthropic` | Claude API for data generation |
| `datasets` | HuggingFace dataset format + push |
| `transformers` | Model loading, tokenizer, training |
| `peft` | LoRA adapters |
| `trl` | SFTTrainer (simplifies instruction fine-tuning) |
| `evaluate` | ROUGE, BERTScore metrics |
| `scikit-learn` | TF-IDF deduplication |
| `pandas` | Data manipulation |
| `python-dotenv` | API key management |

---

## Build order

### Step 0 — Environment check
`scripts/00_check_env.py`
- Verify all imports
- Test Anthropic API connection (generate 1 test entry)
- Test HuggingFace login
- Print versions

### Step 1 — Generate dataset
`scripts/01_generate_dataset.py`
- Load molecule seed list from `data/seed_molecules.csv`
- For each molecule × difficulty combination, call Claude API in batches of 5
- Save raw responses to `data/raw/` as JSON files (one per batch)
- Print progress: category counts, estimated cost

### Step 2 — Validate and clean
`scripts/02_validate_dataset.py`
- Load all raw JSON files
- Validate schema (required fields, field types, length constraints)
- Deduplicate by question similarity (TF-IDF cosine > 0.85)
- Assign sequential IDs (`moliq_0001`, etc.)
- Save clean dataset to `data/MoleculeIQ.jsonl`
- Print: total entries, per-category counts, safety_level distribution

### Step 3 — Push dataset to HuggingFace
`scripts/03_push_dataset_to_hub.py`
- Load `data/MoleculeIQ.jsonl`
- Create train (85%) / test (15%) split
- Push to `Hari5115/MoleculeIQ` with dataset card

### Step 4 — Fine-tune SmolLM2
`scripts/04_finetune_model.py`
- Load `Hari5115/MoleculeIQ` train split
- Format as ChatML instruction pairs
- Apply LoRA config
- Train with SFTTrainer
- Save best checkpoint to `model_output/`
- Print per-epoch: train loss, val loss

### Step 5 — Evaluate
`scripts/05_evaluate_model.py`
- Load fine-tuned model + base model (for comparison)
- Run both on test split
- Compute ROUGE-L and BERTScore F1
- Print side-by-side comparison on 10 sample questions
- Save evaluation report to `results/evaluation_report.txt`

### Step 6 — Push model to HuggingFace
`scripts/06_push_model_to_hub.py`
- Merge LoRA weights into base model
- Push to `Hari5115/MoleculeIQ-SmolLM2-360M`
- Upload model card

---

## Project structure

```
mol-dataset-finetune/
├── spec.md
├── .env                    # ANTHROPIC_API_KEY, HF_TOKEN, HF_USERNAME
├── .env.example
├── .gitignore
├── requirements.txt
├── data/
│   ├── seed_molecules.csv  # molecule name, category, common_names
│   ├── raw/                # raw Claude API responses (gitignored)
│   └── MoleculeIQ.jsonl    # final clean dataset (gitignored)
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_generate_dataset.py
│   ├── 02_validate_dataset.py
│   ├── 03_push_dataset_to_hub.py
│   ├── 04_finetune_model.py
│   ├── 05_evaluate_model.py
│   └── 06_push_model_to_hub.py
├── model_output/           # fine-tuned checkpoint (gitignored)
├── results/                # evaluation reports
└── hf_cards/
    ├── dataset_card.md
    └── model_card.md
```

---

## Key design decisions

1. **Claude Haiku for generation** — ~10x cheaper than Sonnet, quality is sufficient for structured Q&A. Estimated cost for 5,000 entries: ~$6–8.
2. **SmolLM2-Instruct not base** — starting from an instruction-tuned checkpoint means we only need to teach domain knowledge, not the instruction-following format.
3. **LoRA not full fine-tune** — preserves general language ability, avoids catastrophic forgetting, trains in hours on CPU rather than days.
4. **SFTTrainer from trl** — handles ChatML formatting, packing, and gradient accumulation automatically.
5. **Quality over quantity** — 2,300 carefully validated entries beats 10,000 noisy ones. Each entry is reviewed against the quality standard.
