"""
Indian Food Nutrition Database Builder (SQLite + FTS5).

Seeds a deterministic, offline-first SQLite database covering:
- Core Indian cooked dishes & household servings (North, South, East, West, snacks, drinks)
- Household unit gram-weight & density mappings (katori 150ml, piece, ladle, cup, glass)
- Prep / oil-level calorie & fat modifiers (home low-oil vs medium vs restaurant oily)
- Hinglish / regional aliases indexed with SQLite FTS5 for resilient lookup

Values are grounded in ICMR-NIN IFCT 2017 ingredient compositions and standard Indian
home/restaurant recipe yields (per 100g edible cooked weight).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS foods (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    category TEXT NOT NULL,           -- bread, dal, rice, sabzi, south_indian, snack, dairy, protein, beverage, sweet
    region TEXT NOT NULL DEFAULT 'pan_india',
    kcal_per_100g REAL NOT NULL,
    protein_g_per_100g REAL NOT NULL,
    carbs_g_per_100g REAL NOT NULL,
    fat_g_per_100g REAL NOT NULL,
    fiber_g_per_100g REAL NOT NULL DEFAULT 0.0,
    density_g_per_ml REAL NOT NULL DEFAULT 1.0,
    default_unit TEXT NOT NULL,       -- piece, katori_150ml, bowl_250ml, cup_200ml, plate, glass_200ml, tbsp
    default_unit_grams REAL NOT NULL,
    default_prep TEXT NOT NULL DEFAULT 'home_medium_oil',
    source TEXT NOT NULL DEFAULT 'IFCT2017_derived'
);

CREATE TABLE IF NOT EXISTS food_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    food_id INTEGER NOT NULL REFERENCES foods(id) ON DELETE CASCADE,
    alias TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS foods_fts USING fts5(
    canonical_name,
    display_name,
    aliases,
    content='',
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS prep_modifiers (
    prep_style TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    extra_kcal_per_100g REAL NOT NULL DEFAULT 0.0,
    extra_fat_g_per_100g REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS household_units (
    unit_key TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    volume_ml REAL,
    notes TEXT
);
"""


HOUSEHOLD_UNITS = [
    ("piece", "Piece / Count", None, "Whole items like roti, idli, dosa, egg, samosa"),
    ("katori_150ml", "Standard Katori (150 ml)", 150.0, "Typical Indian steel katori"),
    ("large_katori_200ml", "Large Katori (200 ml)", 200.0, "Restaurant or large home katori"),
    ("bowl_250ml", "Medium Bowl (250 ml)", 250.0, "Curd, rice, khichdi, poha, oats bowl"),
    ("cup_200ml", "Cup (200 ml)", 200.0, "Tea/coffee cup or cooked rice cup"),
    ("glass_250ml", "Glass (250 ml)", 250.0, "Milk, lassi, buttermilk, juice glass"),
    ("ladle_50ml", "Serving Spoon / Ladle (~50 ml)", 50.0, "Standard serving karchi"),
    ("plate", "Plate / Serving", None, "Single plated dish serving"),
    ("tbsp", "Tablespoon (15 ml)", 15.0, "Chutney, ghee, oil, pickle"),
    ("tsp", "Teaspoon (5 ml)", 5.0, "Ghee, oil, sugar"),
    ("grams", "Grams (direct)", None, "Direct gram measurement"),
]


PREP_MODIFIERS = [
    ("boiled", "Boiled / steamed with no added fat", 0.0, 0.0),
    ("steamed", "Steamed (idli, dhokla, momos)", 0.0, 0.0),
    ("raw", "Raw / fresh salad / fruit", 0.0, 0.0),
    ("tawa_dry", "Dry roasted on tawa without oil/ghee", 0.0, 0.0),
    ("tawa_light_ghee", "Brushed lightly with ghee (~2g per roti / ~6g per 100g)", 54.0, 6.0),
    ("tawa_ghee_heavy", "Generous ghee or butter on tawa", 108.0, 12.0),
    ("home_low_oil", "Home-cooked with minimal oil/tadka", -18.0, -2.0),
    ("home_medium_oil", "Standard Indian home cooking (baseline)", 0.0, 0.0),
    ("tempered_oil_or_ghee", "Home tadka / tempering (baseline)", 0.0, 0.0),
    ("sauteed_medium_oil", "Pan-sauteed sabzi with moderate oil (baseline)", 0.0, 0.0),
    ("restaurant_oily", "Restaurant / dhaba style rich oil or butter", 55.0, 6.0),
    ("restaurant_creamy", "Restaurant gravy with cream, cashew, or butter", 85.0, 9.0),
    ("shallow_fried", "Shallow-fried on tawa/pan (paratha, tikki, dosa)", 45.0, 5.0),
    ("deep_fried", "Deep-fried (puri, bhatura, pakora, samosa)", 90.0, 10.0),
]


# Each entry: (canonical_name, display_name, category, region, kcal, prot, carb, fat, fiber, density, unit, unit_g, prep, aliases)
SEED_FOODS: list[tuple[Any, ...]] = [
    # --- Breads ---
    ("wheat_roti_plain", "Wheat Roti / Phulka (Plain)", "bread", "pan_india", 275, 9.2, 55.0, 1.8, 7.5, 0.55, "piece", 32, "tawa_dry", ["roti", "chapati", "chapathi", "phulka", "fulka", "atta roti", "gehu roti"]),
    ("wheat_roti_ghee", "Wheat Roti (with Ghee)", "bread", "pan_india", 315, 8.8, 52.0, 7.5, 7.0, 0.58, "piece", 34, "tawa_light_ghee", ["ghee roti", "ghee chapati", "butter roti", "ghee phulka"]),
    ("tawa_paratha_plain", "Plain Tawa Paratha", "bread", "north", 325, 7.8, 49.0, 10.5, 5.8, 0.65, "piece", 70, "shallow_fried", ["paratha", "parantha", "triangle paratha", "plain paratha"]),
    ("aloo_paratha", "Aloo Paratha", "bread", "north", 265, 5.8, 39.0, 9.5, 4.2, 0.78, "piece", 120, "shallow_fried", ["alu paratha", "potato paratha", "stuffed paratha"]),
    ("paneer_paratha", "Paneer Paratha", "bread", "north", 295, 10.5, 34.0, 13.0, 3.8, 0.80, "piece", 125, "shallow_fried", ["cottage cheese paratha"]),
    ("gobi_paratha", "Gobi Paratha", "bread", "north", 250, 6.2, 36.0, 8.8, 4.8, 0.75, "piece", 115, "shallow_fried", ["cauliflower paratha", "gobhi paratha"]),
    ("jowar_bhakri", "Jowar Bhakri", "bread", "west", 260, 7.4, 53.0, 1.9, 6.8, 0.60, "piece", 55, "tawa_dry", ["jowar roti", "sorghum roti", "bhakri"]),
    ("bajra_roti", "Bajra Roti", "bread", "west", 270, 8.2, 50.0, 3.8, 7.2, 0.62, "piece", 55, "tawa_dry", ["bajra bhakri", "pearl millet roti"]),
    ("poori", "Wheat Poori", "bread", "pan_india", 375, 7.5, 48.0, 17.0, 4.0, 0.50, "piece", 35, "deep_fried", ["puri", "luchi", "fried puri"]),
    ("bhatura", "Bhatura", "bread", "north", 355, 7.8, 47.0, 15.0, 2.2, 0.45, "piece", 85, "deep_fried", ["bhature", "chole bhature bread"]),
    ("butter_naan", "Butter Naan", "bread", "north", 315, 8.5, 50.0, 9.0, 2.4, 0.52, "piece", 90, "tawa_light_ghee", ["naan", "tandoori naan", "garlic naan"]),
    ("tandoori_roti", "Tandoori Roti", "bread", "north", 285, 9.0, 56.0, 2.5, 6.5, 0.58, "piece", 65, "tawa_dry", ["tandoor roti", "wheat tandoori roti"]),
    ("kerala_parotta", "Malabar / Kerala Parotta", "bread", "south", 335, 7.2, 48.0, 12.5, 2.1, 0.60, "piece", 85, "shallow_fried", ["parotta", "porotta", "laccha paratha", "maida parotta"]),

    # --- Rice & Grain Dishes ---
    ("steamed_white_rice", "Steamed White Rice", "rice", "pan_india", 130, 2.7, 28.2, 0.3, 0.4, 0.85, "katori_150ml", 130, "boiled", ["chawal", "plain rice", "boiled rice", "bhaat", "sada chawal", "white rice"]),
    ("steamed_brown_rice", "Steamed Brown Rice", "rice", "pan_india", 123, 2.7, 25.6, 1.0, 1.8, 0.85, "katori_150ml", 130, "boiled", ["brown rice", "red rice", "matta rice"]),
    ("jeera_rice", "Jeera Rice", "rice", "north", 165, 3.0, 28.0, 4.5, 0.6, 0.85, "katori_150ml", 135, "home_medium_oil", ["cumin rice", "zeera rice", "ghee rice"]),
    ("veg_pulao", "Vegetable Pulao", "rice", "pan_india", 160, 3.5, 25.5, 4.8, 2.2, 0.85, "bowl_250ml", 210, "home_medium_oil", ["pulao", "pulav", "veg pulav", "matar pulao", "tawa pulao"]),
    ("moong_dal_khichdi", "Moong Dal Khichdi", "rice", "pan_india", 125, 4.5, 19.5, 3.2, 2.4, 0.98, "bowl_250ml", 240, "home_medium_oil", ["khichdi", "khichri", "dal khichdi", "pongal"]),
    ("curd_rice", "Curd Rice", "rice", "south", 118, 3.4, 18.0, 3.5, 0.5, 1.02, "bowl_250ml", 250, "tempered_oil_or_ghee", ["dahi chawal", "thayir sadam", "daddojanam"]),
    ("lemon_rice", "Lemon Rice", "rice", "south", 175, 3.6, 27.5, 5.6, 1.4, 0.86, "bowl_250ml", 215, "tempered_oil_or_ghee", ["chitranna", "elumichai sadam", "tamarind rice", "puliyogare"]),
    ("veg_biryani", "Vegetable Biryani", "rice", "pan_india", 185, 4.2, 27.0, 6.6, 2.3, 0.85, "bowl_250ml", 230, "home_medium_oil", ["veg dum biryani", "paneer biryani", "subz biryani"]),
    ("chicken_biryani", "Chicken Biryani", "rice", "pan_india", 195, 10.5, 22.0, 7.2, 1.2, 0.88, "plate", 300, "home_medium_oil", ["hyderabadi biryani", "dum biryani", "murgh biryani"]),
    ("mutton_biryani", "Mutton Biryani", "rice", "pan_india", 225, 11.2, 21.0, 10.5, 1.0, 0.90, "plate", 300, "home_medium_oil", ["lamb biryani", "gosht biryani"]),

    # --- Dals & Legumes ---
    ("toor_dal_tadka_home", "Toor / Arhar Dal Tadka (Home)", "dal", "pan_india", 112, 5.8, 14.5, 3.4, 3.5, 0.98, "katori_150ml", 145, "tempered_oil_or_ghee", ["yellow dal", "dal tadka", "dal fry", "arhar dal", "tuvar dal", "varan", "pappu"]),
    ("moong_dal_home", "Yellow Moong Dal (Home)", "dal", "pan_india", 104, 6.2, 13.8, 2.6, 3.2, 0.98, "katori_150ml", 145, "home_medium_oil", ["moong dal", "mung dal", "split moong"]),
    ("masoor_dal_home", "Masoor Dal (Home)", "dal", "pan_india", 108, 6.4, 14.2, 2.8, 3.4, 0.98, "katori_150ml", 145, "home_medium_oil", ["red lentil dal", "kali masoor", "masur dal"]),
    ("dal_makhani", "Dal Makhani", "dal", "north", 168, 6.2, 15.5, 9.0, 3.8, 1.02, "katori_150ml", 150, "restaurant_creamy", ["black dal", "urad dal makhani", "kali dal"]),
    ("rajma_masala", "Rajma Masala", "dal", "north", 132, 5.8, 17.5, 4.2, 4.6, 1.02, "katori_150ml", 150, "home_medium_oil", ["rajma", "kidney bean curry", "rajma chawal curry"]),
    ("chole_masala", "Chole / Chana Masala", "dal", "north", 148, 6.4, 18.8, 5.2, 5.0, 1.00, "katori_150ml", 150, "home_medium_oil", ["chole", "chana masala", "kabuli chana", "pindi chole"]),
    ("kala_chana_curry", "Kala Chana Curry", "dal", "pan_india", 135, 6.8, 17.2, 4.2, 5.6, 1.00, "katori_150ml", 150, "home_medium_oil", ["black chana", "kadala curry", "desichana"]),
    ("sambar", "Sambar", "dal", "south", 72, 3.1, 10.2, 2.1, 2.4, 1.02, "katori_150ml", 150, "tempered_oil_or_ghee", ["sambhar", "drumstick sambar", "tiffin sambar"]),
    ("rasam", "Rasam", "dal", "south", 36, 1.1, 5.8, 1.0, 0.8, 1.01, "katori_150ml", 150, "tempered_oil_or_ghee", ["tomato rasam", "pepper rasam", "saaru"]),
    ("kadhi_pakora", "Kadhi Pakora", "dal", "north", 138, 4.2, 12.5, 7.8, 1.5, 1.00, "katori_150ml", 150, "home_medium_oil", ["kadhi", "dahi kadhi", "gujarati kadhi", "besan kadhi"]),

    # --- Sabzis & Curries ---
    ("aloo_gobi_dry", "Aloo Gobi (Dry)", "sabzi", "north", 118, 2.6, 14.0, 5.8, 3.0, 0.82, "katori_150ml", 120, "sauteed_medium_oil", ["aloo gobhi", "cauliflower potato sabzi"]),
    ("aloo_matar", "Aloo Matar Gravy", "sabzi", "north", 112, 3.2, 14.5, 4.6, 3.2, 0.95, "katori_150ml", 140, "home_medium_oil", ["potato peas curry", "aloo mutter"]),
    ("bhindi_masala", "Bhindi Masala / Fry", "sabzi", "pan_india", 126, 2.5, 11.2, 7.8, 3.8, 0.72, "katori_150ml", 105, "sauteed_medium_oil", ["bhindi", "okra sabzi", "ladyfinger fry", "bhendi"]),
    ("baingan_bharta", "Baingan Bharta", "sabzi", "north", 110, 2.1, 10.5, 6.6, 3.6, 0.90, "katori_150ml", 130, "sauteed_medium_oil", ["brinjal bharta", "eggplant mash", "wangyache bharit"]),
    ("mix_veg_sabzi", "Mix Veg Sabzi", "sabzi", "pan_india", 122, 3.2, 12.0, 6.8, 3.5, 0.85, "katori_150ml", 125, "sauteed_medium_oil", ["mixed vegetable", "veg kolhapuri", "veg kadhai", "poriyal", "palya"]),
    ("lauki_sabzi", "Lauki / Bottle Gourd Sabzi", "sabzi", "pan_india", 68, 1.4, 7.2, 3.8, 2.0, 0.92, "katori_150ml", 135, "home_low_oil", ["ghiya", "doodhi", "sorakaya", "bottle gourd curry"]),
    ("palak_paneer", "Palak Paneer", "sabzi", "north", 162, 8.4, 6.8, 11.4, 2.6, 0.98, "katori_150ml", 145, "home_medium_oil", ["spinach paneer", "saag paneer"]),
    ("paneer_butter_masala", "Paneer Butter Masala", "sabzi", "north", 225, 8.2, 10.5, 16.8, 1.8, 1.00, "katori_150ml", 150, "restaurant_creamy", ["shahi paneer", "kadhai paneer", "paneer tikka masala", "matar paneer"]),
    ("paneer_bhurji", "Paneer Bhurji", "sabzi", "north", 215, 12.4, 5.5, 15.8, 1.2, 0.85, "katori_150ml", 125, "sauteed_medium_oil", ["scrambled paneer"]),
    ("soya_chunks_curry", "Soya Chunks Curry", "protein", "pan_india", 145, 14.5, 11.0, 4.8, 3.8, 0.92, "katori_150ml", 140, "home_medium_oil", ["nutrela curry", "soyabean sabzi", "meal maker curry"]),
    ("home_chicken_curry", "Home-Style Chicken Curry", "protein", "pan_india", 168, 16.5, 4.8, 9.2, 1.0, 1.00, "katori_150ml", 155, "home_medium_oil", ["chicken curry", "murgh curry", "chicken masala"]),
    ("butter_chicken", "Butter Chicken", "protein", "north", 218, 14.2, 7.8, 14.5, 1.0, 1.02, "katori_150ml", 160, "restaurant_creamy", ["murgh makhani", "chicken tikka masala"]),
    ("fish_curry", "Indian Fish Curry", "protein", "east", 152, 15.0, 4.2, 8.2, 0.8, 1.00, "katori_150ml", 155, "home_medium_oil", ["macher jhol", "kerala fish curry", "goan fish curry"]),
    ("egg_curry", "Egg Curry", "protein", "pan_india", 158, 9.2, 5.5, 10.8, 1.0, 1.00, "katori_150ml", 160, "home_medium_oil", ["anda curry", "egg masala"]),
    ("boiled_egg", "Boiled Egg (Whole)", "protein", "pan_india", 155, 12.6, 1.1, 10.6, 0.0, 1.03, "piece", 50, "boiled", ["ubla anda", "egg", "hard boiled egg"]),
    ("masala_omelette", "Indian Masala Omelette", "protein", "pan_india", 185, 11.2, 3.2, 14.0, 0.5, 0.85, "piece", 110, "shallow_fried", ["omelette", "egg bhurji", "anda bhurji"]),
    ("tandoori_chicken", "Tandoori Chicken / Tikka", "protein", "north", 175, 24.0, 3.2, 7.2, 0.4, 0.95, "piece", 120, "tawa_dry", ["chicken tikka", "grilled chicken"]),

    # --- South Indian Tiffins & Breakfast ---
    ("idli", "Steamed Idli", "south_indian", "south", 145, 4.2, 29.5, 0.8, 1.8, 0.65, "piece", 45, "steamed", ["rice idli", "rava idli", "thatte idli"]),
    ("plain_dosa", "Plain Dosa", "south_indian", "south", 210, 4.8, 34.0, 6.0, 1.6, 0.55, "piece", 90, "shallow_fried", ["dosa", "sada dosa", "paper dosa", "neer dosa"]),
    ("masala_dosa", "Masala Dosa", "south_indian", "south", 205, 4.5, 31.0, 7.2, 2.2, 0.70, "piece", 180, "shallow_fried", ["mysore masala dosa", "ghee roast dosa", "potato dosa"]),
    ("uttapam", "Onion / Veg Uttapam", "south_indian", "south", 185, 4.8, 30.0, 5.2, 2.4, 0.72, "piece", 130, "shallow_fried", ["uthappam", "onion uttapam", "pesarattu"]),
    ("medu_vada", "Medu Vada", "south_indian", "south", 295, 7.8, 31.0, 15.5, 3.6, 0.68, "piece", 55, "deep_fried", ["vada", "uzhunnu vada", "garelu", "dahi vada"]),
    ("coconut_chutney", "Coconut Chutney", "south_indian", "south", 215, 3.6, 10.5, 18.0, 4.2, 1.00, "tbsp", 25, "raw", ["nariyal chutney", "white chutney", "peanut chutney"]),
    ("poha", "Kanda / Batata Poha", "snack", "west", 158, 3.2, 26.5, 4.5, 2.2, 0.68, "bowl_250ml", 175, "tempered_oil_or_ghee", ["kanda poha", "indori poha", "flattened rice"]),
    ("rava_upma", "Rava / Suji Upma", "snack", "south", 162, 4.0, 24.5, 5.2, 2.4, 0.88, "bowl_250ml", 200, "tempered_oil_or_ghee", ["upma", "uppittu", "vermicelli upma", "semiya upma"]),
    ("besan_chilla", "Besan Chilla", "snack", "north", 195, 9.2, 23.5, 7.2, 4.6, 0.68, "piece", 80, "shallow_fried", ["moong dal chilla", "cheela", "pudla"]),
    ("khaman_dhokla", "Khaman Dhokla", "snack", "west", 160, 5.8, 25.0, 4.2, 2.8, 0.62, "piece", 40, "steamed", ["dhokla", "khaman"]),

    # --- Street Food & Snacks ---
    ("samosa", "Punjabi Aloo Samosa", "snack", "pan_india", 308, 5.4, 34.0, 16.8, 3.2, 0.65, "piece", 85, "deep_fried", ["aloo samosa", "samosa"]),
    ("vada_pav", "Vada Pav", "snack", "west", 265, 6.2, 38.5, 9.6, 3.0, 0.58, "piece", 125, "deep_fried", ["wada pav", "batata vada"]),
    ("pav_bhaji", "Pav Bhaji (with 2 Pav)", "snack", "west", 215, 5.2, 28.5, 9.0, 3.2, 0.85, "plate", 280, "restaurant_oily", ["bhaji pav", "butter pav bhaji"]),
    ("pakora", "Onion / Aloo Pakora", "snack", "pan_india", 315, 6.5, 32.0, 18.0, 3.4, 0.60, "piece", 30, "deep_fried", ["bhajiya", "bajji", "pakoda", "bread pakora"]),
    ("pani_puri", "Pani Puri / Golgappa", "snack", "pan_india", 220, 4.5, 35.0, 7.0, 2.8, 0.55, "plate", 150, "deep_fried", ["golgappa", "puchka", "sev puri", "bhel puri"]),

    # --- Dairy, Sides, Beverages & Sweets ---
    ("plain_curd", "Plain Curd / Dahi", "dairy", "pan_india", 65, 3.6, 4.5, 3.6, 0.0, 1.03, "katori_150ml", 150, "raw", ["dahi", "yogurt", "curd", "boondi raita", "raita"]),
    ("green_salad", "Indian Kachumber / Green Salad", "sabzi", "pan_india", 28, 1.1, 5.4, 0.2, 2.2, 0.62, "katori_150ml", 90, "raw", ["salad", "cucumber tomato onion", "kachumber"]),
    ("masala_chai", "Masala Chai (Milk + Sugar)", "beverage", "pan_india", 62, 1.9, 8.8, 2.1, 0.0, 1.02, "cup_200ml", 150, "boiled", ["chai", "tea", "milk tea", "cutting chai", "filter coffee"]),
    ("sweet_lassi", "Sweet Lassi", "beverage", "north", 96, 2.8, 14.5, 3.0, 0.0, 1.05, "glass_250ml", 250, "raw", ["lassi", "mango lassi"]),
    ("chaas_buttermilk", "Masala Chaas / Buttermilk", "beverage", "pan_india", 24, 1.2, 2.4, 1.1, 0.0, 1.01, "glass_250ml", 250, "raw", ["chaas", "mattha", "neer mor", "buttermilk"]),
    ("gulab_jamun", "Gulab Jamun", "sweet", "pan_india", 335, 4.2, 52.0, 12.2, 0.6, 1.10, "piece", 45, "deep_fried", ["jamun", "kala jamun"]),
    ("kheer", "Rice Kheer / Payasam", "sweet", "pan_india", 155, 3.8, 24.5, 4.6, 0.4, 1.05, "katori_150ml", 150, "boiled", ["payasam", "seviyan kheer", "phirni"]),
    ("ghee", "Pure Cow / Buffalo Ghee", "dairy", "pan_india", 900, 0.0, 0.0, 100.0, 0.0, 0.91, "tsp", 5, "raw", ["desi ghee", "clarified butter", "butter"]),
    ("mango_pickle", "Indian Mango / Mixed Pickle", "sabzi", "pan_india", 195, 1.8, 14.0, 14.5, 2.8, 1.05, "tbsp", 15, "raw", ["achar", "achaar", "pickle"]),
]


def build_database(db_path: Path, extra_json: Path | None = None) -> dict[str, int]:
    """Create and seed the offline Indian nutrition SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO household_units(unit_key, label, volume_ml, notes) VALUES (?, ?, ?, ?)",
            HOUSEHOLD_UNITS,
        )
        conn.executemany(
            "INSERT INTO prep_modifiers(prep_style, description, extra_kcal_per_100g, extra_fat_g_per_100g) VALUES (?, ?, ?, ?)",
            PREP_MODIFIERS,
        )

        rows = list(SEED_FOODS)
        if extra_json and extra_json.exists():
            extra_items = json.loads(extra_json.read_text(encoding="utf-8"))
            for item in extra_items:
                rows.append(
                    (
                        item["canonical_name"],
                        item["display_name"],
                        item["category"],
                        item.get("region", "pan_india"),
                        float(item["kcal_per_100g"]),
                        float(item["protein_g_per_100g"]),
                        float(item["carbs_g_per_100g"]),
                        float(item["fat_g_per_100g"]),
                        float(item.get("fiber_g_per_100g", 0.0)),
                        float(item.get("density_g_per_ml", 1.0)),
                        item["default_unit"],
                        float(item["default_unit_grams"]),
                        item.get("default_prep", "home_medium_oil"),
                        item.get("aliases", []),
                    )
                )

        alias_count = 0
        for row in rows:
            (
                canonical_name,
                display_name,
                category,
                region,
                kcal,
                prot,
                carb,
                fat,
                fiber,
                density,
                unit,
                unit_g,
                prep,
                aliases,
            ) = row
            cur = conn.execute(
                """
                INSERT INTO foods (
                    canonical_name, display_name, category, region,
                    kcal_per_100g, protein_g_per_100g, carbs_g_per_100g,
                    fat_g_per_100g, fiber_g_per_100g, density_g_per_ml,
                    default_unit, default_unit_grams, default_prep
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canonical_name,
                    display_name,
                    category,
                    region,
                    kcal,
                    prot,
                    carb,
                    fat,
                    fiber,
                    density,
                    unit,
                    unit_g,
                    prep,
                ),
            )
            food_id = cur.lastrowid
            for alias in aliases:
                conn.execute(
                    "INSERT INTO food_aliases(food_id, alias) VALUES (?, ?)",
                    (food_id, alias),
                )
                alias_count += 1
            conn.execute(
                "INSERT INTO foods_fts(rowid, canonical_name, display_name, aliases) VALUES (?, ?, ?, ?)",
                (food_id, canonical_name.replace("_", " "), display_name, " | ".join(aliases)),
            )

        conn.commit()
        return {
            "foods": len(rows),
            "aliases": alias_count,
            "prep_modifiers": len(PREP_MODIFIERS),
            "household_units": len(HOUSEHOLD_UNITS),
        }
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline Indian nutrition SQLite DB")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("nutrition_db/indian_nutrition.db"),
        help="Destination SQLite file path",
    )
    parser.add_argument(
        "--extra-json",
        type=Path,
        default=None,
        help="Optional JSON file with additional Indian dishes to merge",
    )
    args = parser.parse_args()
    stats = build_database(args.output, args.extra_json)
    print(f"Built {args.output}: {stats}")


if __name__ == "__main__":
    main()
