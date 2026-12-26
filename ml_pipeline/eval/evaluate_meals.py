"""
Evaluation Harness for Gemma 4 E4B / E2B Indian Meal Extraction.

Computes:
- Valid JSON rate & strict schema validity rate
- Dish detection Precision, Recall, F1 (canonicalized via indian_nutrition.db)
- Total meal Gram MAE (g) and MAPE (%)
- Deterministic Calorie MAE (kcal), Calorie MAPE (%), and Protein/Carb/Fat MAE (g)

Supports evaluating saved predictions JSONL (from PyTorch, GGUF, or on-device LiteRT-LM)
so you can compare Zero-Shot vs Fine-Tuned vs Quantized Mobile identically.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.schema import parse_model_json, validate_meal_json  # noqa: E402
from nutrition_db.lookup import IndianNutritionLookup  # noqa: E402


def _canonical_item_set(meal: dict[str, Any], db: IndianNutritionLookup) -> set[str]:
    names: set[str] = set()
    for item in meal.get("items", []):
        raw = str(item.get("canonical_name") or item.get("display_name") or item.get("name") or "")
        resolved = db.resolve_food(raw)
        names.add(resolved[0]["canonical_name"] if resolved else raw.strip().lower())
    return names


def evaluate_predictions(
    ground_truth_jsonl: Path,
    predictions_jsonl: Path,
    db_path: Path,
) -> dict[str, Any]:
    gt_by_id: dict[str, dict[str, Any]] = {}
    with ground_truth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                gt_by_id[str(rec["id"])] = rec

    preds_by_id: dict[str, Any] = {}
    with predictions_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                preds_by_id[str(rec["id"])] = rec

    total = len(gt_by_id)
    if total == 0:
        raise ValueError("Ground truth file is empty")

    json_valid = 0
    schema_valid = 0
    tp = fp = fn = 0
    gram_abs_errs: list[float] = []
    gram_pct_errs: list[float] = []
    kcal_abs_errs: list[float] = []
    kcal_pct_errs: list[float] = []
    prot_abs_errs: list[float] = []
    carb_abs_errs: list[float] = []
    fat_abs_errs: list[float] = []
    per_meal_details: list[dict[str, Any]] = []

    with IndianNutritionLookup(db_path) as db:
        for meal_id, gt_rec in gt_by_id.items():
            gt_target = gt_rec["target"]
            gt_calc = db.calculate_meal(gt_target)
            gt_totals = gt_calc["totals"]
            gt_items = _canonical_item_set(gt_target, db)

            pred_rec = preds_by_id.get(meal_id)
            parsed: dict[str, Any] | None = None
            parse_err: str | None = "missing_prediction"

            if pred_rec is not None:
                if isinstance(pred_rec.get("prediction"), dict):
                    parsed, parse_err = pred_rec["prediction"], None
                elif isinstance(pred_rec.get("raw_output"), str):
                    parsed, parse_err = parse_model_json(pred_rec["raw_output"])

            if parsed is None:
                fn += len(gt_items)
                per_meal_details.append({"id": meal_id, "status": "parse_failed", "error": parse_err})
                continue

            json_valid += 1
            schema_errs = validate_meal_json(parsed)
            if not schema_errs:
                schema_valid += 1

            pred_items = _canonical_item_set(parsed, db)
            tp += len(gt_items & pred_items)
            fp += len(pred_items - gt_items)
            fn += len(gt_items - pred_items)

            pred_calc = db.calculate_meal(parsed)
            pred_totals = pred_calc["totals"]

            g_err = abs(pred_totals["grams"] - gt_totals["grams"])
            k_err = abs(pred_totals["kcal"] - gt_totals["kcal"])
            gram_abs_errs.append(g_err)
            kcal_abs_errs.append(k_err)
            if gt_totals["grams"] > 0:
                gram_pct_errs.append(100.0 * g_err / gt_totals["grams"])
            if gt_totals["kcal"] > 0:
                kcal_pct_errs.append(100.0 * k_err / gt_totals["kcal"])

            prot_abs_errs.append(abs(pred_totals["protein_g"] - gt_totals["protein_g"]))
            carb_abs_errs.append(abs(pred_totals["carbs_g"] - gt_totals["carbs_g"]))
            fat_abs_errs.append(abs(pred_totals["fat_g"] - gt_totals["fat_g"]))

            per_meal_details.append(
                {
                    "id": meal_id,
                    "gt_kcal": gt_totals["kcal"],
                    "pred_kcal": pred_totals["kcal"],
                    "kcal_abs_err": round(k_err, 1),
                    "gt_grams": gt_totals["grams"],
                    "pred_grams": pred_totals["grams"],
                    "schema_errors": schema_errs,
                }
            )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean = lambda vals: round(sum(vals) / len(vals), 2) if vals else None

    return {
        "total_meals": total,
        "valid_json_rate_pct": round(100.0 * json_valid / total, 2),
        "schema_valid_rate_pct": round(100.0 * schema_valid / total, 2),
        "item_precision": round(precision, 4),
        "item_recall": round(recall, 4),
        "item_f1": round(f1, 4),
        "gram_mae_g": mean(gram_abs_errs),
        "gram_mape_pct": mean(gram_pct_errs),
        "kcal_mae": mean(kcal_abs_errs),
        "kcal_mape_pct": mean(kcal_pct_errs),
        "protein_mae_g": mean(prot_abs_errs),
        "carbs_mae_g": mean(carb_abs_errs),
        "fat_mae_g": mean(fat_abs_errs),
        "details": per_meal_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate meal JSON predictions against weighed ground truth")
    parser.add_argument("--gt-jsonl", type=Path, required=True, help="Ground-truth val/test JSONL")
    parser.add_argument("--pred-jsonl", type=Path, required=True, help="Predictions JSONL (id + raw_output or prediction)")
    parser.add_argument("--db", type=Path, default=Path("nutrition_db/indian_nutrition.db"), help="Indian nutrition SQLite DB")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    report = evaluate_predictions(args.gt_jsonl, args.pred_jsonl, args.db)
    summary = {k: v for k, v in report.items() if k != "details"}
    print(json.dumps(summary, indent=2))
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote full report to {args.report_out}")


if __name__ == "__main__":
    main()
