"""
Deterministic Indian Calorie & Macro Calculator backed by indian_nutrition.db.

Takes structured JSON extracted by Gemma 4 E4B / E2B and computes calories & macros
without letting the SLM do nutrition math.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NutritionMatch:
    canonical_name: str
    display_name: str
    matched_by: str
    grams: float
    prep_style: str
    kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float


class IndianNutritionLookup:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Nutrition database not found at {self.db_path}. Run nutrition_db/build_db.py first."
            )
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "IndianNutritionLookup":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def list_canonical_names(self) -> list[str]:
        rows = self._conn.execute("SELECT canonical_name FROM foods ORDER BY canonical_name").fetchall()
        return [r["canonical_name"] for r in rows]

    def _get_prep_modifier(self, prep_style: str, default_prep: str) -> tuple[float, float]:
        if not prep_style or prep_style == default_prep:
            return 0.0, 0.0
        row = self._conn.execute(
            "SELECT extra_kcal_per_100g, extra_fat_g_per_100g FROM prep_modifiers WHERE prep_style = ?",
            (prep_style,),
        ).fetchone()
        base_row = self._conn.execute(
            "SELECT extra_kcal_per_100g, extra_fat_g_per_100g FROM prep_modifiers WHERE prep_style = ?",
            (default_prep,),
        ).fetchone()
        if not row:
            return 0.0, 0.0
        # Apply delta relative to dish's baked-in baseline prep
        base_kcal = base_row["extra_kcal_per_100g"] if base_row else 0.0
        base_fat = base_row["extra_fat_g_per_100g"] if base_row else 0.0
        return row["extra_kcal_per_100g"] - base_kcal, row["extra_fat_g_per_100g"] - base_fat

    def resolve_food(self, query: str) -> tuple[sqlite3.Row, str] | None:
        normalized = re.sub(r"[^a-z0-9_ ]+", " ", query.lower()).strip()
        slug = re.sub(r"\s+", "_", normalized)

        # 1. Exact canonical_name match
        row = self._conn.execute(
            "SELECT * FROM foods WHERE canonical_name = ?",
            (slug,),
        ).fetchone()
        if row:
            return row, "exact"

        # 2. Exact alias match
        row = self._conn.execute(
            """
            SELECT f.* FROM foods f
            JOIN food_aliases a ON a.food_id = f.id
            WHERE LOWER(a.alias) = ?
            LIMIT 1
            """,
            (normalized.replace("_", " "),),
        ).fetchone()
        if row:
            return row, "alias"

        # 3. FTS5 full-text match (strict AND across all tokens so e.g. 'steamed broccoli' never matches 'steamed rice')
        stop_adjectives = {"steamed", "boiled", "fried", "plain", "grilled", "roasted", "fresh", "raw", "cooked", "home", "style"}
        tokens = [t for t in normalized.replace("_", " ").split() if len(t) > 1]
        if not tokens:
            return None

        and_query = " AND ".join(f'"{t}"' for t in tokens)
        row = self._conn.execute(
            """
            SELECT f.* FROM foods_fts
            JOIN foods f ON f.id = foods_fts.rowid
            WHERE foods_fts MATCH ?
            ORDER BY bm25(foods_fts)
            LIMIT 1
            """,
            (and_query,),
        ).fetchone()
        if row:
            return row, "fts5_and"

        # Fallback: match all non-generic noun tokens with AND (never match solely on 'steamed'/'fried')
        core_tokens = [t for t in tokens if t not in stop_adjectives]
        if core_tokens and core_tokens != tokens:
            core_query = " AND ".join(f'"{t}"' for t in core_tokens)
            row = self._conn.execute(
                """
                SELECT f.* FROM foods_fts
                JOIN foods f ON f.id = foods_fts.rowid
                WHERE foods_fts MATCH ?
                ORDER BY bm25(foods_fts)
                LIMIT 1
                """,
                (core_query,),
            ).fetchone()
            if row:
                return row, "fts5_core"
        return None

    @staticmethod
    def _parse_positive_float(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value) if float(value) > 0 else None
        if isinstance(value, str):
            m = re.search(r"-?\d+(?:\.\d+)?", value)
            if m:
                val = float(m.group(0))
                return val if val > 0 else None
        return None

    def calculate_item(
        self,
        name: str,
        grams: Any = None,
        prep_style: Any = None,
        unit_count: Any = None,
    ) -> NutritionMatch | None:
        resolved = self.resolve_food(name)
        if not resolved:
            return None
        food, matched_by = resolved

        parsed_grams = self._parse_positive_float(grams)
        parsed_count = self._parse_positive_float(unit_count)
        if parsed_grams is None:
            parsed_grams = float(food["default_unit_grams"]) * (parsed_count or 1.0)
        parsed_grams = max(0.0, parsed_grams)

        effective_prep = str(prep_style).strip() if isinstance(prep_style, str) and prep_style.strip() else food["default_prep"]
        delta_kcal, delta_fat = self._get_prep_modifier(effective_prep, food["default_prep"])

        kcal_100 = max(10.0, float(food["kcal_per_100g"]) + delta_kcal)
        fat_100 = max(0.0, float(food["fat_g_per_100g"]) + delta_fat)
        factor = parsed_grams / 100.0

        return NutritionMatch(
            canonical_name=food["canonical_name"],
            display_name=food["display_name"],
            matched_by=matched_by,
            grams=round(parsed_grams, 1),
            prep_style=effective_prep,
            kcal=round(kcal_100 * factor, 1),
            protein_g=round(float(food["protein_g_per_100g"]) * factor, 1),
            carbs_g=round(float(food["carbs_g_per_100g"]) * factor, 1),
            fat_g=round(fat_100 * factor, 1),
            fiber_g=round(float(food["fiber_g_per_100g"]) * factor, 1),
        )

    def calculate_meal(self, prediction: dict[str, Any]) -> dict[str, Any]:
        """Compute deterministic totals for a Gemma 4 extracted meal JSON object."""
        matches: list[dict[str, Any]] = []
        unmatched: list[str] = []
        totals = {"grams": 0.0, "kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0, "fiber_g": 0.0}

        raw_items = prediction.get("items", [])
        if not isinstance(raw_items, list):
            raw_items = []

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            query = item.get("canonical_name") or item.get("display_name") or item.get("name", "")
            result = self.calculate_item(
                name=str(query),
                grams=item.get("estimated_grams"),
                prep_style=item.get("prep_style"),
                unit_count=item.get("unit_count"),
            )
            if not result:
                unmatched.append(str(query))
                continue
            matches.append(
                {
                    "canonical_name": result.canonical_name,
                    "display_name": result.display_name,
                    "matched_by": result.matched_by,
                    "grams": result.grams,
                    "prep_style": result.prep_style,
                    "kcal": result.kcal,
                    "protein_g": result.protein_g,
                    "carbs_g": result.carbs_g,
                    "fat_g": result.fat_g,
                    "fiber_g": result.fiber_g,
                }
            )
            totals["grams"] += result.grams
            totals["kcal"] += result.kcal
            totals["protein_g"] += result.protein_g
            totals["carbs_g"] += result.carbs_g
            totals["fat_g"] += result.fat_g
            totals["fiber_g"] += result.fiber_g

        return {
            "items": matches,
            "unmatched": unmatched,
            "totals": {k: round(v, 1) for k, v in totals.items()},
        }
