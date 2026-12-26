"""
Dataset Preparation & Multimodal Augmentation Pipeline for Gemma 4 E4B / E2B.

Supports:
1. Custom weighed Indian meal manifests (JSONL) with photo + AR depth hint + Hinglish/English voice notes.
2. Multimodal modality-dropout augmentation: generates variants with (photo only), (photo + depth),
   (photo + voice), and (photo + depth + voice) so the on-device model handles missing sensors gracefully.
3. Optional Nutrition5k dish_metadata CSV ingestion to scale general visual gram-estimation training data.
4. --generate-demo mode to produce a validated sample dataset for smoke-testing training & evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.schema import validate_meal_json  # noqa: E402


def _slugify(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower())).strip("_")


def load_indian_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """
    Load weighed Indian meal manifest (JSONL).
    Each line format:
    {
      "id": "meal_0001",
      "image_path": "images/meal_0001.jpg",
      "depth_hint": {"available": true, "plate_diameter_cm": 28.0, "est_total_volume_cm3": 410},
      "voice_note": "2 roti with ghee and 1 katori toor dal",
      "target": {
        "vessel": "steel_thali_28cm",
        "items": [...],
        "clarification_needed": [...]
      }
    }
    """
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            errs = validate_meal_json(rec["target"])
            if errs:
                raise ValueError(f"{manifest_path}:{line_num} failed validation: {errs}")
            records.append(rec)
    return records


def convert_nutrition5k_csv(
    metadata_csv: Path,
    images_root: Path,
    max_samples: int = 2500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Convert Google Nutrition5k dish_metadata CSV rows into our unified meal schema.
    Expected Nutrition5k CSV columns per dish row:
      dish_id, total_calories, total_mass, total_fat, total_carb, total_protein,
      (ingr_id, ingr_name, ingr_grams, ingr_cal, ingr_fat, ingr_carb, ingr_protein)...
    """
    rng = random.Random(seed)
    converted: list[dict[str, Any]] = []

    with metadata_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 13:
                continue
            dish_id = row[0].strip()
            # Common Nutrition5k overhead RGB image path
            candidate_paths = [
                images_root / dish_id / "rgb.png",
                images_root / f"{dish_id}.png",
                images_root / f"{dish_id}.jpg",
            ]
            img_path = next((p for p in candidate_paths if p.exists()), None)
            if img_path is None:
                continue

            items: list[dict[str, Any]] = []
            # Parse repeating 7-column ingredient groups starting at index 6
            idx = 6
            while idx + 2 < len(row):
                ingr_name = row[idx + 1].strip()
                try:
                    ingr_grams = float(row[idx + 2])
                except ValueError:
                    ingr_grams = 0.0
                idx += 7
                if not ingr_name or ingr_grams < 5.0:
                    continue
                items.append(
                    {
                        "canonical_name": _slugify(ingr_name),
                        "display_name": ingr_name.title(),
                        "prep_style": "home_medium_oil",
                        "household_unit": "grams",
                        "unit_count": round(ingr_grams),
                        "estimated_grams": round(ingr_grams),
                        "confidence": 0.85,
                    }
                )

            if not items:
                continue

            total_grams = sum(i["estimated_grams"] for i in items)
            converted.append(
                {
                    "id": f"n5k_{dish_id}",
                    "image_path": str(img_path),
                    "source": "nutrition5k",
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
            )

    rng.shuffle(converted)
    return converted[:max_samples]


def expand_with_modality_dropout(
    records: list[dict[str, Any]],
    seed: int = 42,
    augment_copies: int = 2,
) -> list[dict[str, Any]]:
    """
    Create modality-dropout variants so Gemma 4 learns to use depth + voice when available
    and degrade gracefully when either or both are missing on the phone.
    """
    rng = random.Random(seed)
    expanded: list[dict[str, Any]] = []

    for rec in records:
        # Always keep the full original record
        expanded.append(rec)
        has_depth = bool(rec.get("depth_hint") and rec["depth_hint"].get("available"))
        has_voice = bool(rec.get("voice_note"))

        for copy_idx in range(augment_copies):
            variant = json.loads(json.dumps(rec))
            variant["id"] = f"{rec['id']}_aug{copy_idx + 1}"
            mode = rng.choice(["photo_only", "photo_depth", "photo_voice", "noisy_depth"])

            if mode == "photo_only":
                variant["depth_hint"] = {"available": False}
                variant["voice_note"] = None
            elif mode == "photo_depth" and has_depth:
                variant["voice_note"] = None
            elif mode == "photo_voice" and has_voice:
                variant["depth_hint"] = {"available": False}
            elif mode == "noisy_depth" and has_depth:
                # Simulate ±6% real-world ARCore/ARKit measurement noise
                noise = rng.uniform(0.94, 1.06)
                if "plate_diameter_cm" in variant["depth_hint"]:
                    variant["depth_hint"]["plate_diameter_cm"] = round(
                        float(variant["depth_hint"]["plate_diameter_cm"]) * noise, 1
                    )
                if "est_total_volume_cm3" in variant["depth_hint"]:
                    variant["depth_hint"]["est_total_volume_cm3"] = round(
                        float(variant["depth_hint"]["est_total_volume_cm3"]) * rng.uniform(0.90, 1.10)
                    )
            else:
                variant["depth_hint"] = {"available": False}
                variant["voice_note"] = None

            expanded.append(variant)

    rng.shuffle(expanded)
    return expanded


def split_and_write(
    records: list[dict[str, Any]],
    output_dir: Path,
    val_ratio: float = 0.15,
    augment_train: bool = True,
    seed: int = 42,
) -> dict[str, int]:
    """Split by meal ID (no data leakage across augmentations) and write train.jsonl + val.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    val_records = shuffled[:val_count]
    train_base = shuffled[val_count:]
    train_records = (
        expand_with_modality_dropout(train_base, seed=seed, augment_copies=2)
        if augment_train
        else train_base
    )

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "base_total": len(records),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
    }


def generate_demo_dataset(demo_dir: Path) -> Path:
    """Create a realistic Indian meal demo manifest + dummy RGB images for end-to-end pipeline testing."""
    from PIL import Image, ImageDraw

    images_dir = demo_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    demo_samples = [
        {
            "id": "ind_001",
            "color": (210, 175, 115),
            "depth_hint": {"available": True, "plate_diameter_cm": 28.5, "est_total_volume_cm3": 420},
            "voice_note": "2 phulka with little ghee, 1 katori toor dal and aloo gobi",
            "target": {
                "vessel": "steel_thali_28cm",
                "items": [
                    {
                        "canonical_name": "wheat_roti_ghee",
                        "display_name": "Wheat Roti (with Ghee)",
                        "prep_style": "tawa_light_ghee",
                        "household_unit": "piece",
                        "unit_count": 2,
                        "estimated_grams": 68,
                        "confidence": 0.93,
                    },
                    {
                        "canonical_name": "toor_dal_tadka_home",
                        "display_name": "Toor / Arhar Dal Tadka (Home)",
                        "prep_style": "tempered_oil_or_ghee",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.0,
                        "estimated_grams": 145,
                        "confidence": 0.88,
                    },
                    {
                        "canonical_name": "aloo_gobi_dry",
                        "display_name": "Aloo Gobi (Dry)",
                        "prep_style": "sauteed_medium_oil",
                        "household_unit": "katori_150ml",
                        "unit_count": 0.75,
                        "estimated_grams": 95,
                        "confidence": 0.74,
                    },
                ],
                "clarification_needed": [
                    {"item": "aloo_gobi_dry", "question": "oil_level", "options": ["home_low_oil", "sauteed_medium_oil", "restaurant_oily"]}
                ],
            },
        },
        {
            "id": "ind_002",
            "color": (235, 225, 195),
            "depth_hint": {"available": True, "plate_diameter_cm": 26.0, "est_total_volume_cm3": 360},
            "voice_note": "3 idli with sambar and coconut chutney",
            "target": {
                "vessel": "steel_plate_26cm",
                "items": [
                    {
                        "canonical_name": "idli",
                        "display_name": "Steamed Idli",
                        "prep_style": "steamed",
                        "household_unit": "piece",
                        "unit_count": 3,
                        "estimated_grams": 135,
                        "confidence": 0.95,
                    },
                    {
                        "canonical_name": "sambar",
                        "display_name": "Sambar",
                        "prep_style": "tempered_oil_or_ghee",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.0,
                        "estimated_grams": 150,
                        "confidence": 0.87,
                    },
                    {
                        "canonical_name": "coconut_chutney",
                        "display_name": "Coconut Chutney",
                        "prep_style": "raw",
                        "household_unit": "tbsp",
                        "unit_count": 2.0,
                        "estimated_grams": 50,
                        "confidence": 0.82,
                    },
                ],
                "clarification_needed": [],
            },
        },
        {
            "id": "ind_003",
            "color": (195, 130, 75),
            "depth_hint": {"available": True, "plate_diameter_cm": 24.0, "est_total_volume_cm3": 460},
            "voice_note": "rajma chawal with plain dahi",
            "target": {
                "vessel": "ceramic_plate_24cm",
                "items": [
                    {
                        "canonical_name": "steamed_white_rice",
                        "display_name": "Steamed White Rice",
                        "prep_style": "boiled",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.5,
                        "estimated_grams": 195,
                        "confidence": 0.90,
                    },
                    {
                        "canonical_name": "rajma_masala",
                        "display_name": "Rajma Masala",
                        "prep_style": "home_medium_oil",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.0,
                        "estimated_grams": 155,
                        "confidence": 0.86,
                    },
                    {
                        "canonical_name": "plain_curd",
                        "display_name": "Plain Curd / Dahi",
                        "prep_style": "raw",
                        "household_unit": "katori_150ml",
                        "unit_count": 0.5,
                        "estimated_grams": 75,
                        "confidence": 0.89,
                    },
                ],
                "clarification_needed": [],
            },
        },
        {
            "id": "ind_004",
            "color": (220, 195, 95),
            "depth_hint": {"available": False},
            "voice_note": "kanda poha and 1 cup masala chai",
            "target": {
                "vessel": "bowl_250ml",
                "items": [
                    {
                        "canonical_name": "poha",
                        "display_name": "Kanda / Batata Poha",
                        "prep_style": "tempered_oil_or_ghee",
                        "household_unit": "bowl_250ml",
                        "unit_count": 1.0,
                        "estimated_grams": 175,
                        "confidence": 0.88,
                    },
                    {
                        "canonical_name": "masala_chai",
                        "display_name": "Masala Chai (Milk + Sugar)",
                        "prep_style": "boiled",
                        "household_unit": "cup_200ml",
                        "unit_count": 1.0,
                        "estimated_grams": 150,
                        "confidence": 0.84,
                    },
                ],
                "clarification_needed": [
                    {"item": "masala_chai", "question": "sugar_level", "options": ["no_sugar", "1_tsp_sugar", "2_tsp_sugar"]}
                ],
            },
        },
        {
            "id": "ind_005",
            "color": (205, 110, 65),
            "depth_hint": {"available": True, "plate_diameter_cm": 27.0, "est_total_volume_cm3": 480},
            "voice_note": "restaurant paneer butter masala with 2 butter naan",
            "target": {
                "vessel": "restaurant_plate_27cm",
                "items": [
                    {
                        "canonical_name": "paneer_butter_masala",
                        "display_name": "Paneer Butter Masala",
                        "prep_style": "restaurant_creamy",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.25,
                        "estimated_grams": 190,
                        "confidence": 0.85,
                    },
                    {
                        "canonical_name": "butter_naan",
                        "display_name": "Butter Naan",
                        "prep_style": "tawa_light_ghee",
                        "household_unit": "piece",
                        "unit_count": 2.0,
                        "estimated_grams": 180,
                        "confidence": 0.91,
                    },
                ],
                "clarification_needed": [],
            },
        },
        {
            "id": "ind_006",
            "color": (190, 165, 110),
            "depth_hint": {"available": True, "plate_diameter_cm": 26.0, "est_total_volume_cm3": 390},
            "voice_note": "1 masala dosa with sambar",
            "target": {
                "vessel": "steel_plate_26cm",
                "items": [
                    {
                        "canonical_name": "masala_dosa",
                        "display_name": "Masala Dosa",
                        "prep_style": "shallow_fried",
                        "household_unit": "piece",
                        "unit_count": 1.0,
                        "estimated_grams": 185,
                        "confidence": 0.92,
                    },
                    {
                        "canonical_name": "sambar",
                        "display_name": "Sambar",
                        "prep_style": "tempered_oil_or_ghee",
                        "household_unit": "katori_150ml",
                        "unit_count": 0.75,
                        "estimated_grams": 115,
                        "confidence": 0.83,
                    },
                ],
                "clarification_needed": [
                    {"item": "masala_dosa", "question": "ghee_amount", "options": ["low_oil", "medium_oil", "ghee_roast"]}
                ],
            },
        },
        {
            "id": "ind_007",
            "color": (175, 140, 85),
            "depth_hint": {"available": True, "plate_diameter_cm": 25.0, "est_total_volume_cm3": 340},
            "voice_note": "2 aloo paratha with dahi",
            "target": {
                "vessel": "steel_plate_25cm",
                "items": [
                    {
                        "canonical_name": "aloo_paratha",
                        "display_name": "Aloo Paratha",
                        "prep_style": "shallow_fried",
                        "household_unit": "piece",
                        "unit_count": 2.0,
                        "estimated_grams": 240,
                        "confidence": 0.90,
                    },
                    {
                        "canonical_name": "plain_curd",
                        "display_name": "Plain Curd / Dahi",
                        "prep_style": "raw",
                        "household_unit": "katori_150ml",
                        "unit_count": 1.0,
                        "estimated_grams": 150,
                        "confidence": 0.92,
                    },
                ],
                "clarification_needed": [],
            },
        },
        {
            "id": "ind_008",
            "color": (185, 120, 70),
            "depth_hint": {"available": True, "plate_diameter_cm": 26.0, "est_total_volume_cm3": 510},
            "voice_note": "1 plate chicken biryani and raita",
            "target": {
                "vessel": "ceramic_plate_26cm",
                "items": [
                    {
                        "canonical_name": "chicken_biryani",
                        "display_name": "Chicken Biryani",
                        "prep_style": "home_medium_oil",
                        "household_unit": "plate",
                        "unit_count": 1.0,
                        "estimated_grams": 310,
                        "confidence": 0.88,
                    },
                    {
                        "canonical_name": "plain_curd",
                        "display_name": "Plain Curd / Dahi",
                        "prep_style": "raw",
                        "household_unit": "katori_150ml",
                        "unit_count": 0.6,
                        "estimated_grams": 90,
                        "confidence": 0.85,
                    },
                ],
                "clarification_needed": [],
            },
        },
    ]

    manifest_path = demo_dir / "indian_meals_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for sample in demo_samples:
            img_path = images_dir / f"{sample['id']}.jpg"
            img = Image.new("RGB", (512, 512), color=sample["color"])
            draw = ImageDraw.Draw(img)
            draw.ellipse((48, 48, 464, 464), outline=(245, 245, 245), width=6)
            draw.text((150, 240), sample["id"], fill=(255, 255, 255))
            img.save(img_path, format="JPEG", quality=90)

            record = {
                "id": sample["id"],
                "image_path": str(img_path),
                "source": "demo_indian",
                "depth_hint": sample["depth_hint"],
                "voice_note": sample["voice_note"],
                "target": sample["target"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multimodal JSONL splits for Gemma 4 fine-tuning")
    parser.add_argument("--indian-manifest", type=Path, default=None, help="Path to custom weighed Indian meals JSONL")
    parser.add_argument("--nutrition5k-csv", type=Path, default=None, help="Optional Nutrition5k dish_metadata CSV")
    parser.add_argument("--nutrition5k-images", type=Path, default=None, help="Root folder for Nutrition5k RGB images")
    parser.add_argument("--max-n5k", type=int, default=2000, help="Max Nutrition5k samples to mix in")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output folder for train/val JSONL")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument("--no-augment", action="store_true", help="Disable modality-dropout augmentation")
    parser.add_argument("--generate-demo", action="store_true", help="Generate a synthetic demo dataset for smoke testing")
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    if args.generate_demo:
        demo_manifest = generate_demo_dataset(Path("data/demo"))
        print(f"Generated demo manifest at {demo_manifest}")
        records.extend(load_indian_manifest(demo_manifest))

    if args.indian_manifest:
        records.extend(load_indian_manifest(args.indian_manifest))

    if args.nutrition5k_csv and args.nutrition5k_images:
        n5k = convert_nutrition5k_csv(args.nutrition5k_csv, args.nutrition5k_images, max_samples=args.max_n5k)
        print(f"Loaded {len(n5k)} Nutrition5k records")
        records.extend(n5k)

    if not records:
        raise SystemExit("No dataset records found. Pass --indian-manifest or --generate-demo.")

    stats = split_and_write(
        records,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        augment_train=not args.no_augment,
    )
    print(f"Prepared dataset splits in {args.output_dir}: {stats}")


if __name__ == "__main__":
    main()
