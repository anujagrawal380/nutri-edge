"""
Public-Only Indian-Focused Dataset Builder (v2) for Gemma 4 E4B / E2B.

Key v2 upgrades for Indian accuracy:
1. Multi-Dish Indian Thali Plates (`SohlHealth/sohl-multidish-yolo-dataset`, MIT license):
   377 real Indian home/restaurant plates with 2-6 dishes per plate & bounding boxes ->
   teaches multi-item thali decomposition, roti/idli counting, and relative portion scaling.
2. Clean Single-Dish Indian Grounding (`bharat-raghunathan/indian-foods-dataset` [CC0] +
   `Prateek-044/enhanced-indian-food-classification` [43 authentic Indian classes]):
   - Uncued photo-only images ALWAYS use canonical 1-serving defaults + `clarification_needed`
     (eliminates unlearnable random count noise seen in v1).
   - Voice+depth cued images (~55%) vary serving counts + Hinglish/English oil/ghee prep cues
     ("bina ghee ke", "kam tel", "restaurant style", "1.5 katori") with realistic ±12% AR depth jitter.
3. Weighed Multi-Item Scale Anchor (`mmathys/food-nutrients` / Nutrition5k):
   - Realistic ±12% AR depth sensor noise + 40% photo-only dropout so the model learns true visual
     portion cues instead of relying on noiseless synthetic volume.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.data.prepare_dataset import split_and_write  # noqa: E402
from ml_pipeline.schema import validate_meal_json  # noqa: E402
from nutrition_db.lookup import IndianNutritionLookup  # noqa: E402


# Maps public Indian dataset labels -> canonical names in expanded 126-dish indian_nutrition.db
INDIAN_CLASS_TO_CANONICAL: dict[str, str] = {
    "biryani": "veg_biryani",
    "veg_biryani": "veg_biryani",
    "chicken_biryani": "chicken_biryani",
    "mutton_biryani": "mutton_biryani",
    "egg_biryani": "egg_biryani",
    "cholebhature": "chole_bhature_combo",
    "chole_bhature": "chole_bhature_combo",
    "chana_masala": "chole_masala",
    "chole": "chole_masala",
    "dal": "toor_dal_tadka_home",
    "dal_tadka": "toor_dal_tadka_home",
    "dal_fry": "toor_dal_tadka_home",
    "dal_makhani": "dal_makhani",
    "chana_dal": "chana_dal_home",
    "moong_dal": "moong_dal_home",
    "dhokla": "khaman_dhokla",
    "khaman": "khaman_dhokla",
    "dosa": "plain_dosa",
    "plain_dosa": "plain_dosa",
    "masala_dosa": "masala_dosa",
    "rava_dosa": "rava_dosa",
    "pesarattu": "pesarattu",
    "uttapam": "uttapam",
    "idli": "idli",
    "appam": "appam",
    "puttu": "puttu",
    "pongal": "ven_pongal",
    "medu_vada": "medu_vada",
    "vada": "medu_vada",
    "naan": "butter_naan",
    "butter_naan": "butter_naan",
    "kulcha": "kulcha",
    "roti": "wheat_roti_plain",
    "chapati": "wheat_roti_plain",
    "phulka": "wheat_roti_plain",
    "tandoori_roti": "tandoori_roti",
    "missi_roti": "missi_roti",
    "thepla": "methi_thepla",
    "paratha": "tawa_paratha_plain",
    "aloo_paratha": "aloo_paratha",
    "paneer_paratha": "paneer_paratha",
    "gobi_paratha": "gobi_paratha",
    "parotta": "kerala_parotta",
    "poori": "poori",
    "puri": "poori",
    "bhatura": "bhatura",
    "pakora": "pakora",
    "paneer": "paneer_butter_masala",
    "palak_paneer": "palak_paneer",
    "matar_paneer": "matar_paneer",
    "paneer_butter_masala": "paneer_butter_masala",
    "shahi_paneer": "shahi_paneer",
    "kadai_paneer": "kadai_paneer",
    "kadhai_paneer": "kadai_paneer",
    "paneer_tikka": "paneer_tikka",
    "kofta": "malai_kofta",
    "malai_kofta": "malai_kofta",
    "panipuri": "pani_puri",
    "pani_puri": "pani_puri",
    "pavbhaji": "pav_bhaji",
    "pav_bhaji": "pav_bhaji",
    "misal_pav": "misal_pav",
    "vadapav": "vada_pav",
    "vada_pav": "vada_pav",
    "dabeli": "dabeli",
    "kathiroll": "kathi_roll",
    "kathi_roll": "kathi_roll",
    "samosa": "samosa",
    "kachori": "kachori",
    "aloo_tikki": "aloo_tikki",
    "dahi_puri": "dahi_puri",
    "bhel_puri": "dahi_puri",
    "momos": "steamed_momos",
    "poha": "poha",
    "upma": "rava_upma",
    "sabudana_khichdi": "sabudana_khichdi",
    "sabudana_vada": "sabudana_vada",
    "litti_chokha": "litti_chokha",
    "rajma": "rajma_masala",
    "sambar": "sambar",
    "rasam": "rasam",
    "kadhi": "kadhi_pakora",
    "bhindi_masala": "bhindi_masala",
    "aloo_gobi": "aloo_gobi_dry",
    "aloo_matar": "aloo_matar",
    "dum_aloo": "dum_aloo",
    "baingan_bharta": "baingan_bharta",
    "sarson_ka_saag": "sarson_ka_saag",
    "avial": "avial",
    "undhiyu": "undhiyu",
    "butter_chicken": "butter_chicken",
    "chicken_curry": "home_chicken_curry",
    "chicken_tikka": "tandoori_chicken",
    "tandoori_chicken": "tandoori_chicken",
    "chicken_65": "chicken_65",
    "mutton_curry": "mutton_curry",
    "fish_curry": "fish_curry",
    "prawn_curry": "prawn_curry",
    "egg_curry": "egg_curry",
    "gulab_jamun": "gulab_jamun",
    "jalebi": "jalebi",
    "rasgulla": "rasgulla",
    "rasmalai": "rasmalai",
    "laddu": "laddu",
    "ladoo": "laddu",
    "kaju_katli": "kaju_katli",
    "barfi": "kaju_katli",
    "gajar_ka_halwa": "gajar_ka_halwa",
    "kheer": "kheer",
    "chai": "masala_chai",
    "masala_chai": "masala_chai",
    "filter_coffee": "filter_coffee",
    "lassi": "sweet_lassi",
    "chaas": "chaas_buttermilk",
    "khichdi": "moong_dal_khichdi",
    "pulao": "veg_pulao",
    "curd_rice": "curd_rice",
    "lemon_rice": "lemon_rice",
    "bisibele_bath": "bisibele_bath",
    "fried_rice": "indian_fried_rice",
    "curd": "plain_curd",
    "raita": "plain_curd",
    "salad": "green_salad",
}

# Maps SOHL multi-dish YOLO category names -> canonical DB food + discrete/continuous behavior
SOHL_CLASS_MAP: dict[str, tuple[str, bool]] = {
    "bread_or_roti_naan": ("wheat_roti_plain", True),
    "curry_dish": ("indian_curry_generic", False),
    "rice_dish": ("steamed_white_rice", False),
    "dry_vegetable": ("indian_dry_sabzi_generic", False),
    "snack_item": ("samosa", True),
    "sweet_item": ("gulab_jamun", True),
    "accompaniment": ("plain_curd", False),
    "dal_or_sambar": ("toor_dal_tadka_home", False),
    "drink": ("masala_chai", False),
    "eggs": ("boiled_egg", True),
    "fish_dish": ("fish_curry", False),
    "fruits": ("fresh_fruit_bowl", False),
    "salad": ("green_salad", False),
    "soup": ("indian_soup", False),
    "south_indian_breakfast": ("idli", True),
}

HINGLISH_PREP_CUES: dict[str, list[tuple[str, str]]] = {
    "bread": [
        ("tawa_dry", "bina ghee ke"),
        ("tawa_dry", "plain dry, no ghee"),
        ("tawa_light_ghee", "thoda ghee lagake"),
        ("tawa_light_ghee", "with light ghee"),
    ],
    "sabzi": [
        ("home_low_oil", "kam tel mein ghar ka"),
        ("home_low_oil", "home cooked low oil"),
        ("sauteed_medium_oil", "ghar ka medium oil"),
        ("restaurant_oily", "restaurant style oily"),
    ],
    "dal": [
        ("home_low_oil", "plain boiled kam tel"),
        ("tempered_oil_or_ghee", "ghar ka tadka dal"),
        ("restaurant_oily", "dhaba style tadka"),
    ],
    "protein": [
        ("home_low_oil", "home style less oil"),
        ("home_medium_oil", "ghar ka medium gravy"),
        ("restaurant_creamy", "restaurant creamy gravy"),
    ],
}

VOICE_TEMPLATES = {
    "piece": [
        "{count_str} {name}{prep_suffix}",
        "had {count_str} {name}{prep_suffix}",
        "{count_str} piece {name}{prep_suffix}",
    ],
    "katori_150ml": [
        "{count_str} katori {name}{prep_suffix}",
        "{count_str} choti katori {name}{prep_suffix}",
        "{count_str} small bowl {name}{prep_suffix}",
    ],
    "bowl_250ml": [
        "{count_str} bowl {name}{prep_suffix}",
        "{count_str} medium bowl {name}{prep_suffix}",
    ],
    "plate": [
        "{count_str} plate {name}{prep_suffix}",
        "about {count_str} plate {name}{prep_suffix}",
    ],
    "cup_200ml": ["{count_str} cup {name}{prep_suffix}"],
    "glass_250ml": ["{count_str} glass {name}{prep_suffix}"],
    "tbsp": ["{count_str} spoon {name}{prep_suffix}"],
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


def _noisy_depth_hint(est_vol_ml: float, rng: random.Random, plate_choices: list[float]) -> dict[str, Any]:
    """Simulate realistic mobile ARCore/ARKit depth sensor readings with ±12% noise."""
    noisy_vol = max(25, round(est_vol_ml * rng.uniform(0.88, 1.12)))
    noisy_plate = round(rng.choice(plate_choices) * rng.uniform(0.95, 1.05), 1)
    return {
        "available": True,
        "plate_diameter_cm": noisy_plate,
        "est_total_volume_cm3": noisy_vol,
    }


def convert_hf_nutrition5k_row(
    row: dict[str, Any],
    idx: int,
    images_dir: Path,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    """
    Convert a row from `mmathys/food-nutrients` or `arunapb/nutrition5k-foodseg103`.
    Applies realistic ±12% AR depth jitter and 40% photo-only dropout so validation & training
    never leak noiseless `volume = grams * 1.05`.
    """
    rng = rng or random.Random(idx + 17)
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

    # 60% noisy AR depth, 40% pure photo-only
    depth_hint: dict[str, Any] = (
        _noisy_depth_hint(total_grams * 1.05, rng, [24.0, 25.0, 26.0])
        if rng.random() < 0.60
        else {"available": False}
    )

    record = {
        "id": f"n5k_{dish_id}",
        "image_path": str(img_path),
        "source": "nutrition5k_hf",
        "depth_hint": depth_hint,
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
    Convert a single-dish Indian classification image into clean, learnable supervision:
    - Uncued (~45%): ALWAYS canonical 1.0 standard serving + `clarification_needed` (zero random count noise!).
    - Cued (~55%): Varies count + Hinglish/English oil/prep note + realistic ±12% noisy AR depth hint.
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
    prep_style = str(food["default_prep"])

    cued = rng.random() < 0.55
    voice_note: str | None = None
    depth_hint: dict[str, Any] = {"available": False}
    clarifications: list[dict[str, Any]] = []

    if cued:
        if unit == "piece":
            unit_count = float(rng.choice([1, 2, 2, 3]))
        else:
            unit_count = float(rng.choice([0.5, 0.75, 1.0, 1.0, 1.25, 1.5]))

        prep_suffix = ""
        cat_cues = HINGLISH_PREP_CUES.get(str(food["category"]))
        if cat_cues and rng.random() < 0.65:
            prep_style, spoken_prep = rng.choice(cat_cues)
            prep_suffix = f", {spoken_prep}"

        est_grams = max(15, round(unit_grams * unit_count))
        est_vol = est_grams / density

        templates = VOICE_TEMPLATES.get(unit, ["{count_str} {name}{prep_suffix}"])
        count_str = str(int(unit_count)) if unit_count.is_integer() else str(unit_count)
        spoken_name = raw_label.replace("_", " ").lower()
        voice_note = rng.choice(templates).format(
            count_str=count_str, name=spoken_name, prep_suffix=prep_suffix
        )
        depth_hint = _noisy_depth_hint(est_vol, rng, [22.0, 24.0, 26.0, 28.0])
        confidence = 0.88
    else:
        # Uncued web photo: always predict standard 1-serving default & flag portion clarification
        unit_count = 1.0
        est_grams = max(15, round(unit_grams))
        confidence = 0.65
        clarifications.append(
            {
                "item": food["canonical_name"],
                "question": "portion_size",
                "options": ["small", "medium", "large"],
            }
        )

    if food["category"] in {"sabzi", "dal", "protein"} and not (cued and prep_style != food["default_prep"]):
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
                    "prep_style": prep_style,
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


def convert_sohl_yolo_plate(
    image_path: Path,
    label_path: Path,
    class_names: dict[int, str],
    idx: int,
    images_dir: Path,
    db: IndianNutritionLookup,
    rng: random.Random,
) -> dict[str, Any] | None:
    """
    Convert a multi-dish Indian plate from `SohlHealth/sohl-multidish-yolo-dataset` (2-6 items/plate).
    Uses YOLO bounding-box counts (for breads/idlis/eggs) and normalized box areas (for curries/dal/rice)
    to generate realistic multi-item Indian thali targets.
    """
    from PIL import Image

    if not label_path.exists():
        return None

    boxes_by_class: dict[str, list[float]] = defaultdict(list)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            bw = max(0.01, min(1.0, float(parts[3])))
            bh = max(0.01, min(1.0, float(parts[4])))
        except ValueError:
            continue
        raw_cls = _slugify(class_names.get(cls_id, ""))
        if raw_cls in SOHL_CLASS_MAP:
            boxes_by_class[raw_cls].append(bw * bh)

    if len(boxes_by_class) < 2:
        return None

    items: list[dict[str, Any]] = []
    voice_parts: list[str] = []
    total_vol = 0.0

    for raw_cls, areas in boxes_by_class.items():
        canonical, is_discrete = SOHL_CLASS_MAP[raw_cls]
        resolved = db.resolve_food(canonical)
        if resolved is None:
            continue
        food, _ = resolved
        unit = str(food["default_unit"])
        unit_grams = float(food["default_unit_grams"])
        density = max(0.3, float(food["density_g_per_ml"]))

        if is_discrete:
            unit_count = float(min(6, max(1, len(areas))))
        else:
            # Map total box area on plate to realistic katori/bowl fraction (0.5 -> 1.5)
            area_sum = sum(areas)
            if area_sum < 0.045:
                unit_count = 0.5
            elif area_sum < 0.11:
                unit_count = 0.75
            elif area_sum < 0.22:
                unit_count = 1.0
            else:
                unit_count = 1.25

        est_grams = max(15, round(unit_grams * unit_count))
        total_vol += est_grams / density

        items.append(
            {
                "canonical_name": food["canonical_name"],
                "display_name": food["display_name"],
                "prep_style": food["default_prep"],
                "household_unit": unit,
                "unit_count": unit_count,
                "estimated_grams": est_grams,
                "confidence": 0.78,
            }
        )
        cnt_s = str(int(unit_count)) if unit_count.is_integer() else str(unit_count)
        u_short = "katori" if "katori" in unit else ("bowl" if "bowl" in unit else "")
        short_name = food["display_name"].split("(")[0].split("/")[0].strip().lower()
        voice_parts.append(f"{cnt_s} {u_short} {short_name}".replace("  ", " ").strip())

    if len(items) < 2:
        return None

    cued = rng.random() < 0.55
    voice_note = ", ".join(voice_parts) if cued else None
    depth_hint = _noisy_depth_hint(total_vol, rng, [26.0, 28.0, 30.0]) if cued else {"available": False}

    pil_img = Image.open(image_path)
    saved_path = _save_pil_rgb(pil_img, images_dir / f"ind_thali_{idx:04d}.jpg")

    record = {
        "id": f"ind_thali_{idx:04d}",
        "image_path": str(saved_path),
        "source": "sohl_multidish_thali",
        "depth_hint": depth_hint,
        "voice_note": voice_note,
        "target": {
            "vessel": "steel_thali_28cm",
            "items": items[:8],
            "clarification_needed": [] if cued else [
                {"item": items[0]["canonical_name"], "question": "oil_level", "options": ["home_low_oil", "home_medium_oil", "restaurant_oily"]}
            ],
        },
    }
    return None if validate_meal_json(record["target"]) else record


def _load_sohl_class_names(repo_dir: Path) -> dict[int, str]:
    """Read YOLO class id -> name mapping from dataset_info.json or dataset.yaml."""
    info_path = repo_dir / "dataset_info.json"
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            names = info.get("classes") or info.get("names")
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
        except Exception:
            pass

    yaml_path = repo_dir / "dataset.yaml"
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8")
        # Parse simple YAML list or `0: name` mapping without requiring PyYAML
        mapping: dict[int, str] = {}
        list_idx = 0
        in_names = False
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("names:"):
                in_names = True
                inline = s.split("names:", 1)[1].strip()
                if inline.startswith("[") and inline.endswith("]"):
                    vals = [v.strip().strip("'\"") for v in inline[1:-1].split(",") if v.strip()]
                    return {i: v for i, v in enumerate(vals)}
                continue
            if in_names:
                if not s or (not line.startswith((" ", "\t", "-")) and ":" in s):
                    in_names = False
                    continue
                if s.startswith("- "):
                    mapping[list_idx] = s[2:].strip().strip("'\"")
                    list_idx += 1
                elif ":" in s:
                    k, v = s.split(":", 1)
                    if k.strip().isdigit():
                        mapping[int(k.strip())] = v.strip().strip("'\"")
        if mapping:
            return mapping

    # Fallback default SOHL class order
    default_order = [
        "bread_or_Roti_naan", "curry_dish", "rice_dish", "dry_vegetable", "snack_item",
        "sweet_item", "accompaniment", "Dal_or_sambar", "drink", "eggs",
        "fish_dish", "fruits", "pasta", "salad", "soup", "south_indian_breakfast",
    ]
    return {i: n for i, n in enumerate(default_order)}


def load_sohl_multidish_plates(
    images_dir: Path,
    db: IndianNutritionLookup,
    rng: random.Random,
    max_samples: int = 400,
) -> list[dict[str, Any]]:
    """Download and parse SohlHealth/sohl-multidish-yolo-dataset multi-dish Indian plates."""
    from huggingface_hub import snapshot_download

    print("[Download] Loading multi-dish Indian thali dataset: SohlHealth/sohl-multidish-yolo-dataset ...")
    local_dir = Path(snapshot_download(repo_id="SohlHealth/sohl-multidish-yolo-dataset", repo_type="dataset"))
    class_names = _load_sohl_class_names(local_dir)

    img_files = sorted(
        [p for p in (local_dir / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    )
    rng.shuffle(img_files)

    # Index label files by stem for fast matching across train/val/flat layouts
    label_by_stem = {p.stem: p for p in (local_dir / "labels").rglob("*.txt")}

    records: list[dict[str, Any]] = []
    for idx, img_p in enumerate(img_files):
        if len(records) >= max_samples:
            break
        lbl_p = label_by_stem.get(img_p.stem)
        if not lbl_p:
            continue
        rec = convert_sohl_yolo_plate(img_p, lbl_p, class_names, idx, images_dir, db, rng)
        if rec is not None:
            records.append(rec)
    print(f"[OK] Added {len(records)} multi-dish Indian thali plates from SohlHealth/sohl-multidish-yolo-dataset")
    return records


def load_public_datasets(
    output_dir: Path,
    db_path: Path,
    n5k_samples: int = 700,
    indian_samples: int = 2000,
    thali_samples: int = 400,
    use_enhanced_43: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Download public Hugging Face datasets and convert them into our v2 Indian-focused mix."""
    from datasets import load_dataset

    rng = random.Random(seed)
    images_dir = output_dir / "public_images"
    records: list[dict[str, Any]] = []

    # 1. Weighed multi-item scale anchor (Nutrition5k mirror with realistic noisy/dropout depth)
    if n5k_samples > 0:
        for repo in ("mmathys/food-nutrients", "arunapb/nutrition5k-foodseg103"):
            try:
                print(f"[Download] Loading weighed portion anchor: {repo} ...")
                ds = load_dataset(repo, split="train")
                indices = list(range(len(ds)))
                rng.shuffle(indices)
                count = 0
                for idx in indices:
                    if count >= n5k_samples:
                        break
                    rec = convert_hf_nutrition5k_row(ds[idx], idx, images_dir / "n5k", rng=rng)
                    if rec is not None:
                        records.append(rec)
                        count += 1
                print(f"[OK] Added {count} weighed plates from {repo}")
                break
            except Exception as exc:
                print(f"[WARN] Could not load {repo}: {exc}")

    # 2. Indian single-dish + multi-dish thali datasets
    with IndianNutritionLookup(db_path) as db:
        # 2a. Real multi-dish Indian plates (2-6 items per plate, MIT license)
        if thali_samples > 0:
            try:
                thali_recs = load_sohl_multidish_plates(
                    images_dir / "ind_thali", db, rng, max_samples=thali_samples
                )
                records.extend(thali_recs)
            except Exception as exc:
                print(f"[WARN] Could not load SohlHealth/sohl-multidish-yolo-dataset: {exc}")

        if indian_samples > 0:
            # 2b. CC0 Indian Foods Dataset (15 classes)
            cc0_quota = indian_samples // 3 if use_enhanced_43 else indian_samples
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

            # 2c. Enhanced Indian Food Classification (43 authentic Indian classes)
            if use_enhanced_43:
                cc0_added = sum(1 for r in records if r["source"] == "ind_cc0")
                enh_quota = max(0, indian_samples - cc0_added)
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
                        if count >= enh_quota:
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
    parser = argparse.ArgumentParser(description="Build v2 Indian-focused public dataset for Gemma 4")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output directory")
    parser.add_argument("--db", type=Path, default=Path("nutrition_db/indian_nutrition.db"), help="Indian nutrition DB")
    parser.add_argument("--n5k-samples", type=int, default=700, help="Nutrition5k weighed anchor plates")
    parser.add_argument("--indian-samples", type=int, default=2000, help="Single-dish Indian food images")
    parser.add_argument("--thali-samples", type=int, default=400, help="Multi-dish Indian thali plates (SOHL)")
    parser.add_argument("--cc0-only", action="store_true", help="Use CC0 Indian subset only")
    parser.add_argument("--val-ratio", type=float, default=0.12, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    records = load_public_datasets(
        output_dir=args.output_dir,
        db_path=args.db,
        n5k_samples=args.n5k_samples,
        indian_samples=args.indian_samples,
        thali_samples=args.thali_samples,
        use_enhanced_43=not args.cc0_only,
        seed=args.seed,
    )
    if not records:
        raise SystemExit("No records downloaded. Check network access / Hugging Face availability.")

    stats = split_and_write(
        records, output_dir=args.output_dir, val_ratio=args.val_ratio, augment_train=True, seed=args.seed
    )
    print(f"[Done] Built v2 Indian-focused training splits in {args.output_dir}: {stats}")


if __name__ == "__main__":
    main()
