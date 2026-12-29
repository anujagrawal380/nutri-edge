"""End-to-end CPU tests for Indian nutrition DB, Gemma 4 data pipeline, and eval harness."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.data.prepare_dataset import generate_demo_dataset, load_indian_manifest, split_and_write
from ml_pipeline.eval.evaluate_meals import evaluate_predictions
from ml_pipeline.schema import build_gemma4_conversation, parse_model_json, validate_meal_json
from nutrition_db.build_db import build_database
from nutrition_db.lookup import IndianNutritionLookup


class TestIndianFoodSLMPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "indian_nutrition.db"
        build_database(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_nutrition_db_exact_alias_and_fts_lookup(self) -> None:
        with IndianNutritionLookup(self.db_path) as db:
            # Exact canonical lookup
            roti = db.calculate_item("wheat_roti_ghee", grams=68)
            self.assertIsNotNone(roti)
            assert roti is not None
            self.assertEqual(roti.matched_by, "exact")
            self.assertGreater(roti.kcal, 180)

            # Hinglish alias lookup ("phulka" -> wheat_roti_plain)
            phulka = db.calculate_item("phulka", unit_count=2)
            self.assertIsNotNone(phulka)
            assert phulka is not None
            self.assertEqual(phulka.canonical_name, "wheat_roti_plain")
            self.assertEqual(phulka.matched_by, "alias")
            self.assertAlmostEqual(phulka.grams, 64.0)

            # Regional spelling via alias/FTS ("sambhar" -> sambar, "dahi" -> plain_curd)
            sambar = db.calculate_item("sambhar", grams=150)
            self.assertIsNotNone(sambar)
            assert sambar is not None
            self.assertEqual(sambar.canonical_name, "sambar")

            # Prep oil modifier delta: restaurant_oily > home_low_oil for same dish & grams
            low_oil = db.calculate_item("aloo_gobi_dry", grams=150, prep_style="home_low_oil")
            oily = db.calculate_item("aloo_gobi_dry", grams=150, prep_style="restaurant_oily")
            assert low_oil is not None and oily is not None
            self.assertGreater(oily.kcal, low_oil.kcal + 80)

            # Defensive coercion for zero-shot stringified grams (e.g. "150g", "unknown")
            str_grams = db.calculate_item("idli", grams="90g", unit_count="2")
            self.assertIsNotNone(str_grams)
            assert str_grams is not None
            self.assertAlmostEqual(str_grams.grams, 90.0)
            bad_grams = db.calculate_item("idli", grams="approx", unit_count="2")
            self.assertIsNotNone(bad_grams)
            assert bad_grams is not None
            self.assertAlmostEqual(bad_grams.grams, 90.0)

    def test_gemma4_conversation_image_before_text_and_json_parser(self) -> None:
        target = {
            "vessel": "steel_thali_28cm",
            "items": [
                {
                    "canonical_name": "wheat_roti_ghee",
                    "display_name": "Wheat Roti",
                    "prep_style": "tawa_light_ghee",
                    "household_unit": "piece",
                    "unit_count": 2,
                    "estimated_grams": 68,
                    "confidence": 0.9,
                }
            ],
            "clarification_needed": [],
        }
        convo = build_gemma4_conversation(
            image_ref="dummy.jpg",
            target_json=target,
            depth_hint={"available": True, "plate_diameter_cm": 28.0},
            voice_note="2 ghee roti",
        )
        user_content = convo["messages"][1]["content"]
        self.assertEqual(user_content[0]["type"], "image")
        self.assertEqual(user_content[1]["type"], "text")

        # Parser must strip Gemma 4 thought blocks & markdown fences
        raw = "<|channel>thought\nChecking plate size...<channel|>\n```json\n" + json.dumps(target) + "\n```"
        parsed, err = parse_model_json(raw)
        self.assertIsNone(err)
        assert parsed is not None
        self.assertEqual(validate_meal_json(parsed), [])

    def test_dataset_prep_and_eval_harness(self) -> None:
        manifest = generate_demo_dataset(self.tmp_dir / "demo")
        records = load_indian_manifest(manifest)
        self.assertEqual(len(records), 8)

        out_dir = self.tmp_dir / "processed"
        stats = split_and_write(records, out_dir, val_ratio=0.25, augment_train=True, seed=42)
        self.assertEqual(stats["val_rows"], 2)
        self.assertEqual(stats["train_rows"], 6 * 3)  # 6 base + 2 augmented copies each

        # Verify no base ID leakage between train and val
        val_ids = {json.loads(line)["id"] for line in (out_dir / "val.jsonl").read_text().splitlines() if line}
        train_base_ids = {
            json.loads(line)["id"].split("_aug")[0]
            for line in (out_dir / "train.jsonl").read_text().splitlines()
            if line
        }
        self.assertTrue(val_ids.isdisjoint(train_base_ids))

        # Perfect predictions -> 100% valid JSON, 1.0 F1, 0.0 MAE
        pred_path = self.tmp_dir / "preds.jsonl"
        with (out_dir / "val.jsonl").open("r", encoding="utf-8") as fin, pred_path.open("w", encoding="utf-8") as fout:
            for line in fin:
                rec = json.loads(line)
                fout.write(json.dumps({"id": rec["id"], "raw_output": json.dumps(rec["target"])}) + "\n")

        report = evaluate_predictions(out_dir / "val.jsonl", pred_path, self.db_path)
        self.assertEqual(report["valid_json_rate_pct"], 100.0)
        self.assertEqual(report["schema_valid_rate_pct"], 100.0)
        self.assertEqual(report["item_f1"], 1.0)
        self.assertEqual(report["gram_mae_g"], 0.0)
        self.assertEqual(report["kcal_mae"], 0.0)

    def test_public_dataset_converters(self) -> None:
        import random
        from PIL import Image
        from ml_pipeline.data.build_public_dataset import convert_hf_nutrition5k_row, convert_indian_class_row

        dummy_img = Image.new("RGB", (640, 480), color=(200, 150, 100))

        # Test Nutrition5k HF row conversion
        n5k_row = {
            "dish_id": "dish_12345",
            "image": dummy_img,
            "ingredients": [
                {"name": "grilled chicken", "grams": 120.5},
                {"name": "steamed broccoli", "grams": 85.0},
            ],
        }
        rec = convert_hf_nutrition5k_row(n5k_row, 0, self.tmp_dir / "n5k")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(len(rec["target"]["items"]), 2)
        self.assertEqual(rec["target"]["items"][0]["estimated_grams"], 120)

        # Test Indian class conversion mapped to indian_nutrition.db
        with IndianNutritionLookup(self.db_path) as db:
            ind_rec = convert_indian_class_row(
                dummy_img, "masala_dosa", 1, self.tmp_dir / "ind", db, random.Random(7), "ind_43"
            )
        self.assertIsNotNone(ind_rec)
        assert ind_rec is not None
        self.assertEqual(ind_rec["target"]["items"][0]["canonical_name"], "masala_dosa")
        self.assertEqual(validate_meal_json(ind_rec["target"]), [])

        # Test slice evaluation with an unseen Western Nutrition5k dish (not in indian_nutrition.db)
        mixed_gt = self.tmp_dir / "mixed_gt.jsonl"
        mixed_pred = self.tmp_dir / "mixed_pred.jsonl"
        mixed_gt.write_text(
            json.dumps({
                "id": "n5k_999",
                "target": {"vessel": "plate", "items": [{"canonical_name": "steamed_broccoli", "estimated_grams": 100}]},
            }) + "\n" +
            json.dumps({
                "id": "ind_999",
                "target": {"vessel": "plate", "items": [{"canonical_name": "idli", "estimated_grams": 90}]},
            }) + "\n",
            encoding="utf-8",
        )
        mixed_pred.write_text(
            json.dumps({
                "id": "n5k_999",
                "raw_output": json.dumps({"vessel": "plate", "items": [{"canonical_name": "steamed_broccoli", "estimated_grams": 120}]}),
            }) + "\n" +
            json.dumps({
                "id": "ind_999",
                "raw_output": json.dumps({"vessel": "plate", "items": [{"canonical_name": "idli", "estimated_grams": 90}]}),
            }) + "\n",
            encoding="utf-8",
        )
        mixed_report = evaluate_predictions(mixed_gt, mixed_pred, self.db_path)
        self.assertEqual(mixed_report["slices"]["nutrition5k_weighed"]["gram_mae_g"], 20.0)
        self.assertEqual(mixed_report["slices"]["indian"]["gram_mae_g"], 0.0)
        self.assertEqual(mixed_report["kcal_eval_meals"], 1)

    def test_sohl_multidish_thali_and_expanded_db(self) -> None:
        import random
        from PIL import Image
        from ml_pipeline.data.build_public_dataset import convert_sohl_yolo_plate

        with IndianNutritionLookup(self.db_path) as db:
            # Verify v2 expanded Indian DB coverage (>= 120 dishes)
            self.assertGreaterEqual(len(db.list_canonical_names()), 120)
            self.assertIsNotNone(db.resolve_food("kathiroll"))
            self.assertIsNotNone(db.resolve_food("appam"))
            self.assertIsNotNone(db.resolve_food("jalebi"))

            # Simulate a multi-dish Indian thali YOLO annotation: 2 rotis + 1 dal + 1 dry sabzi
            img_path = self.tmp_dir / "thali_01.jpg"
            lbl_path = self.tmp_dir / "thali_01.txt"
            Image.new("RGB", (600, 600), color=(210, 180, 130)).save(img_path)
            lbl_path.write_text(
                "0 0.30 0.30 0.25 0.25\n"
                "0 0.35 0.35 0.25 0.25\n"
                "7 0.70 0.30 0.35 0.35\n"
                "3 0.70 0.70 0.30 0.30\n",
                encoding="utf-8",
            )
            cls_names = {0: "bread_or_Roti_naan", 3: "dry_vegetable", 7: "Dal_or_sambar"}
            rec = convert_sohl_yolo_plate(img_path, lbl_path, cls_names, 1, self.tmp_dir / "out", db, random.Random(3))
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertTrue(rec["id"].startswith("ind_thali_"))
            items_by_name = {i["canonical_name"]: i for i in rec["target"]["items"]}
            self.assertEqual(items_by_name["wheat_roti_plain"]["unit_count"], 2.0)
            self.assertIn("toor_dal_tadka_home", items_by_name)
            self.assertIn("indian_dry_sabzi_generic", items_by_name)

    def test_notebook_valid_json(self) -> None:
        for nb_rel in [
            "ml_pipeline/train/kaggle_colab_gemma4_finetune.ipynb",
            "ml_pipeline/eval/test_my_food_photos.ipynb",
        ]:
            nb = json.loads((ROOT_DIR / nb_rel).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
