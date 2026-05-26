---
language:
  - en
license: mit
tags:
  - chemistry
  - safety
  - ingredients
  - question-answering
  - synthetic
  - moleculeiq
size_categories:
  - 1K<n<10K
task_categories:
  - question-answering
  - text-generation
---

# MoleculeIQ

A high-quality synthetic Q&A dataset about molecular and ingredient safety,
designed for fine-tuning language models to answer everyday chemistry and safety questions.

## Dataset Description

MoleculeIQ contains ~5,000 Q&A pairs covering 6 categories of compounds that
people encounter in food, cosmetics, medications, homes, and the environment.
Each answer follows a strict quality standard: lead with the conclusion,
explain the mechanism, give dose/context, end with an actionable takeaway.

## Categories

| Category | Description | Entries |
|----------|-------------|---------|
| food_additive | Sweeteners, preservatives, colorings, emulsifiers | ~1,000 |
| cosmetic_ingredient | Preservatives, UV filters, actives, surfactants | ~900 |
| household_chemical | Cleaning agents, solvents, disinfectants, pesticides | ~800 |
| medication | OTC drugs, supplements, common prescription compounds | ~800 |
| environmental_chemical | BPA, PFAS, pesticides, heavy metals, air pollutants | ~750 |
| natural_compound | Caffeine, polyphenols, alkaloids, phytoestrogens | ~750 |

## Difficulty Levels

| Level | Style | Share |
|-------|-------|-------|
| beginner | "Is X safe?", "Should I avoid X?" | 40% |
| intermediate | "How does X work?", "What are the risks of X?" | 40% |
| advanced | "Compare X vs Y", "What is the mechanism of X toxicity?" | 20% |

## Fields

```json
{
  "id": "moliq_00001",
  "question": "Is aspartame safe to consume daily?",
  "answer": "At typical dietary levels, yes...",
  "category": "food_additive",
  "molecule": "aspartame",
  "safety_level": "generally_safe",
  "difficulty": "beginner",
  "tags": ["sweetener", "E951", "phenylketonuria", "ADI"]
}
```

## Answer Quality Standard

Every answer in this dataset:
1. Leads with the conclusion in the first sentence
2. Explains the mechanism or reason why
3. Includes dose / exposure context where relevant
4. Ends with a practical, actionable takeaway
5. Is 80–150 words — concise and direct
6. Defines technical terms inline

## Generation

Generated using **Claude claude-haiku-4-5-20251001** ([Anthropic](https://www.anthropic.com))
with structured prompts enforcing the quality standard above.
Validated and deduplicated using TF-IDF cosine similarity (threshold 0.85)
to remove near-duplicate questions.

> This is a synthetically generated dataset. While generation prompts enforce
> scientific accuracy, answers should not be treated as definitive medical or
> toxicological advice.

## Intended Use

- Fine-tuning small language models for ingredient/chemical safety Q&A
- Benchmarking domain-specific question answering
- Research into synthetic dataset quality for LLM specialisation

## Splits

| Split | Examples |
|-------|---------|
| train | ~4,250 |
| test | ~750 |

## Citation

If you use this dataset, please credit:
```
@dataset{moleculeiq2026,
  title  = {MoleculeIQ: Synthetic Q&A for Molecular and Ingredient Safety},
  author = {Hari5115},
  year   = {2026},
  url    = {https://huggingface.co/datasets/Hari5115/MoleculeIQ}
}
```

## License

MIT
