"""
Public-Only Dataset Builder for Gemma 4 E4B / E2B (Zero Custom Photos Required).

Combines three complementary public Hugging Face datasets into our unified Gemma 4 JSONL format:
1. Weighed Multi-Item Portions (Nutrition5k mirror: `mmathys/food-nutrients` or `arunapb/nutrition5k-foodseg103`)
   -> Teaches real pixel-area + AR depth -> exact gram weights across multi-item plates.
2. Indian Cuisine Classification (`bharat-raghunathan/indian-foods-dataset` [CC0, 15 classes]
   and `Prateek-044/enhanced-indian-food-classification` [43 Indian classes])
   -> Teaches Indian dish visual recognition mapped to `indian_nutrition.db` canonical names,
      plus synthetic Hinglish/English voice-note & depth-hint conditioning so the model learns
      to combine visual dish ID with user voice quantities & AR scale cues.
3. Multi-Dish Indian Plates (`SohlHealth/sohl-multidish-yolo-dataset`) [optional]
   -> Teaches Indian thali multi-item decomposition (2-6 items per plate).

Usage (run inside Kaggle / Google Colab or any machine with internet + HuggingFace `datasets`):
  python3 ml_pipeline/data/build_public_dataset.py \
      --output-dir data/processed \
      --n5k-samples 2000 \
      --indian-samples 2000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.data.prepare_dataset import split_and_write  # noqa: E402
from ml_pipeline.schema import validate_meal_json  # noqa: E402
from nutrition_db.lookup import IndianNutritionLookup  # noqa: E402


# Maps common public Indian dataset class labels -> canonical names in indian_nutrition.db
INDIAN_CLASS_TO_CANONICAL: dict[str, str] = {
    "biryani": "veg_biryani",
    "chicken_biryani": "chicken_biryani",
    "mutton_biryani": "mutton_biryani",
    "cholebhature": "chole_masala",
    "chole_bhature": "chole_masala",
    "chana_masala": "chole_masala",
    "dal": "toor_dal_tadka_home",
    "dal_tadka": "toor_dal_tadka_home",
    "dal_makhani": "dal_makhani",
    "dhokla": "khaman_dhokla",
    "dosa": "plain_dosa",
    "masala_dosa": "masala_dosa",
    "idli": "idli",
    "medu_vada": "medu_vada",
    "vada": "medu_vada",
    "naan": "butter_naan",
    "butter_naan": "butter_naan",
    "roti": "wheat_roti_plain",
    "chapati": "wheat_roti_plain",
    "paratha": "tawa_paratha_plain",
    "aloo_paratha": "aloo_paratha",
    "poori": "poori",
    "puri": "poori",
    "pakora": "pakora",
    "paneer": "paneer_butter_masala",
    "palak_paneer": "palak_paneer",
    "paneer_butter_masala": "paneer_butter_masala",
    "shahi_paneer": "paneer_butter_masala",
    "kadai_paneer": "paneer_butter_masala",
    "panipuri": "pani_puri",
    "pani_puri": "pani_puri",
    "pavbhaji": "pav_bhaji",
    "pav_bhaji": "pav_bhaji",
    "vadapav": "vada_pav",
    "vada_pav": "vada_pav",
    "samosa": "samosa",
    "poha": "poha",
    "upma": "rava_upma",
    "rajma": "rajma_masala",
    "sambar": "sambar",
    "bhindi_masala": "bhindi_masala",
    "aloo_gobi": "aloo_gobi_dry",
    "aloo_matar": "aloo_matar",
    "butter_chicken": "butter_chicken",
    "chicken_curry": "home_chicken_curry",
    "gulab_jamun": "gulab_jamun",
    "kheer": "kheer",
    "chai": "masala_chai",
    "lassi": "sweet_lassi",
    "khichdi": "moong_dal_khichdi",
    "pulao": "veg_pulao",
    "curd_rice": "curd_rice",
    "uttapam": "uttapam",
    "kofta": "paneer_butter_masala",
    "jalebi": "gulab_jamun",
    "dabeli": "vada_pav",
    "kathiroll": "tawa_paratha_plain",
}

VOICE_TEMPLATES = {
    "piece": [
        "{count_str} {name}",
        "had {count_str} {name} for meal",
        "{count_str} pieces of {name}",
    ],
    "katori_150ml": [
        "{count_str} katori {name}",
        "{count_str} small bowl {name}",
        "{count_str} katori home style {name}",
    ],
    "bowl_250ml": [
        "{count_str} bowl {name}",
        "{count_str} medium bowl {name}",
    ],
    "plate": [
        "{count_str} plate {name}",
        "about {count_str} plate {name}",
    ],
    "cup_200ml": [
        "{count_str} cup {name}",
    ],
    "glass_250ml": [
        "{count_str} glass {name}",
    ],
}


def _slugify(text: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", text.lower())).strip("_")


def _save_pil_rgb(img: Any, dest: Path, max_side: int = 512) -> Path:
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img = img.convert("RGB")
    w, h = pil_img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        pil_img = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    pil_img.save(dest, format="JPEG", quality=88)
    return dest


def convert_hf_nutrition5k_row(
    row: dict[str, Any],
    idx: int,
    images_dir: Path,
) -> dict[str, Any] | None:
    """
    Convert a single row from `mmathys/food-nutrients` or `arunapb/nutrition5k-foodseg103`
    into our unified meal extraction schema.
    """
    image = row.get("image") or row.get("rgb_image")
    if image is None:
        return None

    raw_ingrs = row.get("ingredients")
    if isinstance(raw_ingrs, str):
        try:
            raw_ingrs = json.loads(raw_ingrs)
        except json.JSONDecodeError:
            raw_ingrs = []

    items: list[dict[str, Any]] = []
    if isinstance(raw_ingrs, list):
        for ing in raw_ingrs:
            if not isinstance(ing, dict):
                continue
            name = str(ing.get("name") or ing.get("ingredient") or "").strip()
            grams = ing.get("grams") or ing.get("weight") or ing.get("mass") or 0
            try:
                grams_f = float(grams)
            except (TypeError, ValueError):
                grams_f = 0.0
            if not name or grams_f < 5.0:
                continue
            items.append(
                {
                    "canonical_name": _slugify(name),
                    "display_name": name.title(),
                    "prep_style": "home_medium_oil",
                    "household_unit": "grams",
                    "unit_count": round(grams_f),
                    "estimated_grams": round(grams_f),
                    "confidence": 0.85,
                }
            )

    if not items:
        return None

    dish_id = str(row.get("dish_id") or row.get("id") or f"n5k_{idx:05d}")
    img_path = _save_pil_rgb(image, images_dir / f"{dish_id}.jpg")
    total_grams = sum(i["estimated_grams"] for i in items)

    record = {
        "id": f"n5k_{dish_id}",
        "image_path": str(img_path),
        "source": "nutrition5k_hf",
        "depth_hint": {
            "available": True,
            "plate_diameter_cm": 25.0,
            "est_total_volume_cm3": round(total_grams * 1.05),
        },
        "voice_note": None,
        "target": {
            "vessel": "cafeteria_plate_25cm",
            "items": items[:10],
            "clarification_needed": [],
        },
    }
    return None if validate_meal_json(record["target"]) else record


def convert_indian_class_row(
    image: Any,
    raw_label: str,
    idx: int,
    images_dir: Path,
    db: IndianNutritionLookup,
    rng: random.Random,
    source_tag: str,
) -> dict[str, Any] | None:
    """
    Convert a single-dish Indian classification image into our structured extraction format.
    Uses `indian_nutrition.db` household units + density, and injects realistic voice/depth
    cues on half the samples while flagging `clarification_needed` on uncued samples so the
    model never pretends to know exact hidden grams from an unscaled web photo.
    """
    slug = _slugify(raw_label)
    mapped = INDIAN_CLASS_TO_CANONICAL.get(slug, slug)
    resolved = db.resolve_food(mapped)
    if resolved is None:
        return None
    food, _ = resolved

    unit = str(food["default_unit"])
    unit_grams = float(food["default_unit_grams"])
    density = max(0.3, float(food["density_g_per_ml"]))

    # Sample realistic serving counts (e.g., 1-3 rotis/idlis, 0.75-1.5 katori)
    if unit == "piece":
        unit_count = float(rng.choice([1, 2, 2, 3]))
    else:
        unit_count = float(rng.choice([0.75, 1.0, 1.0, 1.25, 1.5]))

    est_grams = max(15, round(unit_grams * unit_count))
    est_vol = round(est_grams / density)

    # 50% of Indian samples get a grounded voice+depth cue (high confidence);
    # 50% are photo-only standard serving estimates with explicit clarification_needed
    cued = rng.random() < 0.55
    voice_note: str | None = None
    depth_hint: dict[str, Any] = {"available": False}
    confidence = 0.68
    clarifications: list[dict[str, Any]] = [
        {"item": food["canonical_name"], "question": "portion_size", "options": ["small", "medium", "large"]}
    ]

    if cued:
        templates = VOICE_TEMPLATES.get(unit, ["{count_str} {name}"])
        count_str = str(int(unit_count)) if unit_count.is_integer() else str(unit_count)
        spoken_name = raw_label.replace("_", " ").lower()
        voice_note = rng.choice(templates).format(count_str=count_str, name=spoken_name)
        depth_hint = {
            "available": True,
            "plate_diameter_cm": rng.choice([22.0, 24.0, 26.0, 28.0]),
            "est_total_volume_cm3": est_vol,
        }
        confidence = 0.88
        clarifications = []

    if food["category"] in {"sabzi", "dal", "protein"}:
        clarifications.append(
            {
                "item": food["canonical_name"],
                "question": "oil_level",
                "options": ["home_low_oil", "home_medium_oil", "restaurant_oily"],
            }
        )

    img_path = _save_pil_rgb(image, images_dir / f"{source_tag}_{idx:05d}.jpg")
    record = {
        "id": f"{source_tag}_{idx:05d}",
        "image_path": str(img_path),
        "source": source_tag,
        "depth_hint": depth_hint,
        "voice_note": voice_note,
        "target": {
            "vessel": "indian_plate_or_bowl",
            "items": [
                {
                    "canonical_name": food["canonical_name"],
                    "display_name": food["display_name"],
                    "prep_style": food["default_prep"],
                    "household_unit": unit,
                    "unit_count": unit_count,
                    "estimated_grams": est_grams,
                    "confidence": confidence,
                }
            ],
            "clarification_needed": clarifications,
        },
    }
    return None if validate_meal_json(record["target"]) else record


def load_public_datasets(
    output_dir: Path,
    db_path: Path,
    n5k_samples: int = 2000,
    indian_samples: int = 2000,
    use_enhanced_43: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Download public Hugging Face datasets and convert them into our unified format."""
    from datasets import load_dataset

    rng = random.Random(seed)
    images_dir = output_dir / "public_images"
    records: list[dict[str, Any]] = []

    # 1. Weighed multi-item plates (Nutrition5k mirror on Hugging Face)
    if n5k_samples > 0:
        n5k_loaded = False
        for repo in ("mmathys/food-nutrients", "arunapb/nutrition5k-foodseg103"):
            try:
                print(f"[Download] Loading weighed portion dataset: {repo} ...")
                ds = load_dataset(repo, split="train")
                indices = list(range(len(ds)))
                rng.shuffle(indices)
                count = 0
                for idx in indices:
                    if count >= n5k_samples:
                        break
                    rec = convert_hf_nutrition5k_row(ds[idx], idx, images_dir / "n5k")
                    if rec is not None:
                        records.append(rec)
                        count += 1
                print(f"[OK] Added {count} weighed plates from {repo}")
                n5k_loaded = True
                break
            except Exception as exc:
                print(f"[WARN] Could not load {repo}: {exc}")
        if not n5k_loaded:
            print("[WARN] No Nutrition5k HF mirror could be loaded; continuing with Indian datasets.")

    # 2. Public Indian food image datasets
    if indian_samples > 0:
        with IndianNutritionLookup(db_path) as db:
            # 2a. CC0 Indian Foods Dataset (15 classes)
            cc0_quota = indian_samples // 2 if use_enhanced_43 else indian_samples
            try:
                repo = "bharat-raghunathan/indian-foods-dataset"
                print(f"[Download] Loading Indian food dataset: {repo} ...")
                ds = load_dataset(repo, split="train")
                label_names = ds.features["target"].names
                indices = list(range(len(ds)))
                rng.shuffle(indices)
                count = 0
                for idx in indices:
                    if count >= cc0_quota:
                        break
                    row = ds[idx]
                    label_str = label_names[int(row["target"])]
                    rec = convert_indian_class_row(
                        row["image"], label_str, idx, images_dir / "ind_cc0", db, rng, "ind_cc0"
                    )
                    if rec is not None:
                        records.append(rec)
                        count += 1
                print(f"[OK] Added {count} Indian dishes from {repo}")
            except Exception as exc:
                print(f"[WARN] Could not load bharat-raghunathan/indian-foods-dataset: {exc}")

            # 2b. Enhanced Indian Food Classification (43 authentic Indian classes)
            if use_enhanced_43:
                enh_quota = indian_samples - (len([r for r in records if r["source"] == "ind_cc0"]))
                try:
                    repo = "Prateek-044/enhanced-indian-food-classification"
                    print(f"[Download] Loading 43-class Indian dataset: {repo} ...")
                    ds = load_dataset(repo, split="train")
                    label_col = "label" if "label" in ds.column_names else "target"
                    feat = ds.features.get(label_col)
                    label_names = feat.names if hasattr(feat, "names") else None
                    indices = list(range(len(ds)))
                    rng.shuffle(indices)
                    count = 0
                    for idx in indices:
                        if count >= max(0, enh_quota):
                            break
                        row = ds[idx]
                        raw_val = row[label_col]
                        label_str = label_names[int(raw_val)] if label_names else str(raw_val)
                        rec = convert_indian_class_row(
                            row["image"], label_str, idx, images_dir / "ind_43", db, rng, "ind_43"
                        )
                        if rec is not None:
                            records.append(rec)
                            count += 1
                    print(f"[OK] Added {count} Indian dishes from {repo}")
                except Exception as exc:
                    print(f"[WARN] Could not load Prateek-044/enhanced-indian-food-classification: {exc}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build public-only Indian + weighed food dataset for Gemma 4")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output directory")
    parser.add_argument("--db", type=Path, default=Path("nutrition_db/indian_nutrition.db"), help="Indian nutrition DB")
    parser.add_argument("--n5k-samples", type=int, default=2000, help="Max Nutrition5k weighed plates")
    parser.add_argument("--indian-samples", type=int, default=2000, help="Max Indian food images")
    parser.add_argument("--cc0-only", action="store_true", help="Skip 43-class dataset and use CC0 Indian subset only")
    parser.add_argument("--val-ratio", type=float, default=0.12, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    records = load_public_datasets(
        output_dir=args.output_dir,
        db_path=args.db,
        n5k_samples=args.n5k_samples,
        indian_samples=args.indian_samples,
        use_enhanced_43=not args.cc0_only,
        seed=args.seed,
    )
    if not records:
        raise SystemExit("No records downloaded. Check network access / Hugging Face availability.")

    stats = split_and_write(records, output_dir=args.output_dir, val_ratio=args.val_ratio, augment_train=True, seed=args.seed)
    print(f"[Done] Built public training splits in {args.output_dir}: {stats}")


if __name__ == "__main__":
    main()
