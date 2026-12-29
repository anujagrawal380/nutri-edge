"""
Evaluation Harness for Gemma 4 E4B / E2B Meal Extraction (Overall + Per-Slice).

Computes clean, unbiased metrics:
- Valid JSON rate (%) & strict schema validity rate (%)
- Dish detection Precision, Recall, F1 (canonicalized via indian_nutrition.db)
- Raw Gram MAE (g) & MAPE (%) directly from predicted vs ground-truth JSON `estimated_grams`
  (never distorted by DB coverage gaps on non-Indian items)
- Deterministic Calorie & Macro MAE/MAPE computed via `indian_nutrition.db` ONLY on
  meals where ground-truth items resolve in the DB (reported with `kcal_eval_meals` count)
- Automatic per-slice breakdown: `indian` (`ind_*`) vs `nutrition5k_weighed` (`n5k_*`)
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
    raw_items = meal.get("items", [])
    if not isinstance(raw_items, list):
        return names
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw = str(item.get("canonical_name") or item.get("display_name") or item.get("name") or "")
        if not raw.strip():
            continue
        resolved = db.resolve_food(raw)
        names.add(resolved[0]["canonical_name"] if resolved else raw.strip().lower())
    return names


def _raw_total_grams(meal: dict[str, Any]) -> float:
    total = 0.0
    raw_items = meal.get("items", [])
    if not isinstance(raw_items, list):
        return 0.0
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        val = IndianNutritionLookup._parse_positive_float(item.get("estimated_grams"))
        if val is not None:
            total += val
    return round(total, 1)


def _evaluate_subset(
    gt_items_map: dict[str, dict[str, Any]],
    preds_by_id: dict[str, Any],
    db: IndianNutritionLookup,
    include_details: bool = False,
) -> dict[str, Any]:
    total = len(gt_items_map)
    if total == 0:
        return {"total_meals": 0}

    json_valid = 0
    schema_valid = 0
    tp = fp = fn = 0
    raw_gram_abs_errs: list[float] = []
    raw_gram_pct_errs: list[float] = []
    kcal_abs_errs: list[float] = []
    kcal_pct_errs: list[float] = []
    prot_abs_errs: list[float] = []
    carb_abs_errs: list[float] = []
    fat_abs_errs: list[float] = []
    per_meal_details: list[dict[str, Any]] = []

    for meal_id, gt_rec in gt_items_map.items():
        gt_target = gt_rec["target"]
        gt_raw_grams = _raw_total_grams(gt_target)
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
            if include_details:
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

        # 1. Raw JSON grams (always unbiased regardless of DB coverage)
        pred_raw_grams = _raw_total_grams(parsed)
        g_err = abs(pred_raw_grams - gt_raw_grams)
        raw_gram_abs_errs.append(g_err)
        if gt_raw_grams > 0:
            raw_gram_pct_errs.append(100.0 * g_err / gt_raw_grams)

        # 2. Deterministic DB calories/macros (only on meals with matched GT in DB)
        pred_calc = db.calculate_meal(parsed)
        pred_totals = pred_calc["totals"]
        k_err = None
        if gt_totals["kcal"] > 0 and not gt_calc["unmatched"]:
            k_err = abs(pred_totals["kcal"] - gt_totals["kcal"])
            kcal_abs_errs.append(k_err)
            kcal_pct_errs.append(100.0 * k_err / gt_totals["kcal"])
            prot_abs_errs.append(abs(pred_totals["protein_g"] - gt_totals["protein_g"]))
            carb_abs_errs.append(abs(pred_totals["carbs_g"] - gt_totals["carbs_g"]))
            fat_abs_errs.append(abs(pred_totals["fat_g"] - gt_totals["fat_g"]))

        if include_details:
            per_meal_details.append(
                {
                    "id": meal_id,
                    "gt_raw_grams": gt_raw_grams,
                    "pred_raw_grams": pred_raw_grams,
                    "gram_abs_err": round(g_err, 1),
                    "gt_kcal": gt_totals["kcal"] if k_err is not None else None,
                    "pred_kcal": pred_totals["kcal"] if k_err is not None else None,
                    "kcal_abs_err": round(k_err, 1) if k_err is not None else None,
                    "schema_errors": schema_errs,
                }
            )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean = lambda vals: round(sum(vals) / len(vals), 2) if vals else None

    result: dict[str, Any] = {
        "total_meals": total,
        "valid_json_rate_pct": round(100.0 * json_valid / total, 2),
        "schema_valid_rate_pct": round(100.0 * schema_valid / total, 2),
        "item_precision": round(precision, 4),
        "item_recall": round(recall, 4),
        "item_f1": round(f1, 4),
        "gram_mae_g": mean(raw_gram_abs_errs),
        "gram_mape_pct": mean(raw_gram_pct_errs),
        "kcal_eval_meals": len(kcal_abs_errs),
        "kcal_mae": mean(kcal_abs_errs),
        "kcal_mape_pct": mean(kcal_pct_errs),
        "protein_mae_g": mean(prot_abs_errs),
        "carbs_mae_g": mean(carb_abs_errs),
        "fat_mae_g": mean(fat_abs_errs),
    }
    if include_details:
        result["details"] = per_meal_details
    return result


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

    if not gt_by_id:
        raise ValueError("Ground truth file is empty")

    with IndianNutritionLookup(db_path) as db:
        overall = _evaluate_subset(gt_by_id, preds_by_id, db, include_details=True)

        indian_gt = {k: v for k, v in gt_by_id.items() if k.startswith("ind_")}
        indian_thali_gt = {k: v for k, v in gt_by_id.items() if k.startswith("ind_thali_")}
        indian_single_gt = {k: v for k, v in indian_gt.items() if not k.startswith("ind_thali_")}
        n5k_gt = {k: v for k, v in gt_by_id.items() if k.startswith("n5k_")}

        slices: dict[str, Any] = {}
        if indian_gt:
            slices["indian"] = _evaluate_subset(indian_gt, preds_by_id, db, include_details=False)
        if indian_thali_gt:
            slices["indian_thali"] = _evaluate_subset(indian_thali_gt, preds_by_id, db, include_details=False)
        if indian_single_gt and indian_thali_gt:
            slices["indian_single"] = _evaluate_subset(indian_single_gt, preds_by_id, db, include_details=False)
        if n5k_gt:
            slices["nutrition5k_weighed"] = _evaluate_subset(n5k_gt, preds_by_id, db, include_details=False)
        overall["slices"] = slices
        return overall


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
