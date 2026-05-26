# MoleculeIQ — Synthetic Dataset + LLM Fine-tune

A synthetic Q&A dataset about molecular and ingredient safety, plus a fine-tuned
SmolLM2-360M-Instruct model trained on it.

## What this project produces

| Artefact | HuggingFace |
|---------|-------------|
| Dataset | [Hari5115/MoleculeIQ](https://huggingface.co/datasets/Hari5115/MoleculeIQ) |
| Model | [Hari5115/MoleculeIQ-SmolLM2-360M](https://huggingface.co/Hari5115/MoleculeIQ-SmolLM2-360M) |

## Dataset

3,627 Q&A pairs covering 268 molecules across 6 categories: food additives,
cosmetic ingredients, household chemicals, medications, environmental chemicals,
and natural compounds. Generated via Claude Haiku API, validated and deduplicated
using semantic similarity (sentence-transformers).

## Model

SmolLM2-360M-Instruct fine-tuned with LoRA on MoleculeIQ. Runs on CPU,
answers ingredient/chemical safety questions in plain English.

| Metric | Base SmolLM2 | Fine-tuned |
|--------|-------------|------------|
| ROUGE-L | 0.1349 | 0.1697 (+25.8%) |
| BERTScore F1 | 0.7835 | 0.8096 (+3.3%) |

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY and HF_TOKEN

python scripts/00_check_env.py
python scripts/01_generate_dataset.py --limit 5   # test first
python scripts/01_generate_dataset.py             # full run
python scripts/02_validate_dataset.py
python scripts/03_push_dataset_to_hub.py
python scripts/04_finetune_model.py               # GPU recommended (Colab T4)
python scripts/05_evaluate_model.py
python scripts/06_push_model_to_hub.py
```

## Credits

- Dataset generated using [Claude Haiku](https://www.anthropic.com) by Anthropic
- Base model: [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) by HuggingFace
- Fine-tuning: [trl](https://github.com/huggingface/trl) + [peft](https://github.com/huggingface/peft) by HuggingFace

## License

MIT
