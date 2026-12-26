# NutriEdge — On-Device Multimodal Food & Calorie SLM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anujagrawal380/nutri-edge/blob/main/ml_pipeline/train/kaggle_colab_gemma4_finetune.ipynb)

Offline-first mobile food portion & calorie estimation powered by fine-tuned **Gemma 4 E4B** (8 GB+ RAM phones) and **Gemma 4 E2B** (6 GB mid-range phones), paired with a deterministic SQLite nutrition database, ARKit/ARCore depth hints, and voice notes.

Currently seeded with **Indian cuisine** (IFCT 2017–derived cooked dishes, household units like *katori* / *roti* / *bowl*, and oil/prep modifiers) and designed to expand cleanly across global cuisines.

- **8 GB+ RAM phones:** `Gemma 4 E4B` (`unsloth/gemma-4-E4B-it` → ~3.65 GB `.litertlm`)
- **6 GB mid-range phones:** `Gemma 4 E2B` (`unsloth/gemma-4-E2B-it` → ~2.58 GB `.litertlm`)
- **Inputs:** Meal photo (`512×512`) + optional ARKit/ARCore depth hints + optional voice transcript
- **Output:** Strict JSON (`canonical_name`, `prep_style`, `household_unit`, `unit_count`, `estimated_grams`, `confidence`) resolved deterministically against `nutrition_db/indian_nutrition.db` (zero hallucinated calorie math)

## Repository Layout

```text
nutri-edge/
├── nutrition_db/
│   ├── build_db.py                              # Builds IFCT-grounded SQLite + FTS5 food DB
│   └── lookup.py                                # Deterministic calorie/macro & oil-modifier engine
├── ml_pipeline/
│   ├── schema.py                                # Shared Gemma 4 prompt contract & JSON validator
│   ├── data/
│   │   ├── prepare_dataset.py                   # Custom weighed manifests + Nutrition5k + modality dropout
│   │   └── build_public_dataset.py              # Public-only HF dataset builder (Nutrition5k + Indian food)
│   ├── train/
│   │   ├── train_gemma4_unsloth.py              # CLI QLoRA trainer for E4B & E2B (free T4 compatible)
│   │   └── kaggle_colab_gemma4_finetune.ipynb   # Self-contained Kaggle / Colab GPU notebook
│   ├── kaggle_kernel/
│   │   └── launch_kaggle_job.py                 # Headless Kaggle API GPU kernel launcher
│   ├── eval/evaluate_meals.py                   # Dish F1, Gram MAE/MAPE, Calorie & Macro MAE/MAPE
│   └── export/export_litertlm.sh                # Merge -> INT4 .litertlm converter for Flutter
└── tests/test_pipeline.py                       # End-to-end CPU unit tests
```

## Quickstart

### 1. Run Free GPU Training on Kaggle via API
```bash
pip install kaggle
export KAGGLE_API_TOKEN="<your_token_from_kaggle_settings_api>"
python3 ml_pipeline/kaggle_kernel/launch_kaggle_job.py --tier e4b --push
```

### 2. Or Open in Google Colab (1-Click)
Click the **Open In Colab** badge above, select **Runtime → Change runtime type → T4 GPU**, and run all cells. The notebook automatically clones `anujagrawal380/nutri-edge`, builds `indian_nutrition.db`, downloads the public Nutrition5k + Indian food datasets, fine-tunes `Gemma 4 E4B` (or `E2B`), and evaluates the result.

### 3. Local Setup & Verification (CPU)
```bash
pip install -r requirements.txt
python3 nutrition_db/build_db.py --output nutrition_db/indian_nutrition.db
python3 ml_pipeline/data/prepare_dataset.py --generate-demo --output-dir data/processed
python3 ml_pipeline/train/train_gemma4_unsloth.py \
  --tier e4b --train-jsonl data/processed/train.jsonl --val-jsonl data/processed/val.jsonl --dry-run
python3 -m unittest discover -s tests -v
```

### 4. Export Fine-Tuned Model for Flutter (`flutter_gemma`)
```bash
# On a 64 GB RAM Linux VM:
./ml_pipeline/export/export_litertlm.sh e4b checkpoints/gemma4_e4b_indian_public_v1/merged_16bit exports/e4b
./ml_pipeline/export/export_litertlm.sh e2b checkpoints/gemma4_e2b_indian_public_v1/merged_16bit exports/e2b
```
