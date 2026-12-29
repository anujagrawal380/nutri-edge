"""
Headless Kaggle API GPU Kernel Launcher for NutriEdge Gemma 4 E4B / E2B Fine-Tuning.

Prepares a clean Kaggle kernel bundle (notebook + kernel-metadata.json with GPU & internet enabled),
detects your Kaggle username automatically via the Kaggle CLI / API token, and optionally pushes
the job to run on Kaggle's free GPU T4 right from the command line.

Usage:
  export KAGGLE_API_TOKEN="<token from https://www.kaggle.com/settings/api>"
  python3 ml_pipeline/kaggle_kernel/launch_kaggle_job.py --tier e4b --max-steps 60 --push
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_NOTEBOOK = ROOT_DIR / "ml_pipeline/train/kaggle_colab_gemma4_finetune.ipynb"


def detect_kaggle_username() -> str | None:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"].strip()

    # Check ~/.kaggle/kaggle.json
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
            if data.get("username"):
                return str(data["username"]).strip()
        except Exception:
            pass

    # Check ~/.kaggle/access_token_cache.json populated by newer kaggle-cli
    cache_json = Path.home() / ".kaggle" / "access_token_cache.json"
    if cache_json.exists():
        try:
            data = json.loads(cache_json.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("username"):
                return str(data["username"]).strip()
        except Exception:
            pass

    return None


def prepare_kernel_bundle(
    staging_dir: Path,
    username: str,
    tier: str,
    n5k_samples: int,
    indian_samples: int,
    thali_samples: int,
    epochs: int,
    max_steps: int,
    eval_samples: int = 60,
    slug: str | None = None,
    is_private: bool = True,
) -> Path:
    staging_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf-8"))

    # Patch Cell 2 configuration cleanly for this run
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        joined = "".join(cell.get("source", []))
        if 'MODEL_TIER = "e4b"' in joined:
            joined = joined.replace('MODEL_TIER = "e4b"', f'MODEL_TIER = "{tier}"')
            joined = joined.replace("EPOCHS = 2", f"EPOCHS = {epochs}")
            joined = joined.replace("MAX_STEPS = -1", f"MAX_STEPS = {max_steps}")
            joined = joined.replace("EVAL_MAX_SAMPLES = 60", f"EVAL_MAX_SAMPLES = {eval_samples}")
            joined = joined.replace(
                "--n5k-samples 700 --indian-samples 2000 --thali-samples 400",
                f"--n5k-samples {n5k_samples} --indian-samples {indian_samples} --thali-samples {thali_samples}",
            )
            cell["source"] = [line + "\n" for line in joined.splitlines()[:-1]] + [joined.splitlines()[-1]]
            break

    nb_filename = f"nutri_edge_gemma4_{tier}_train.ipynb"
    (staging_dir / nb_filename).write_text(json.dumps(nb, indent=1), encoding="utf-8")

    kernel_slug = slug or f"nutriedge-gemma-4-{tier}-fine-tune"
    metadata = {
        "id": f"{username}/{kernel_slug}",
        "title": f"NutriEdge Gemma 4 {tier.upper()} Fine-Tune",
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (staging_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return staging_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and push NutriEdge Gemma 4 GPU training job to Kaggle")
    parser.add_argument("--tier", choices=["e4b", "e2b"], default="e4b", help="Model tier to train")
    parser.add_argument("--username", type=str, default=None, help="Kaggle username (auto-detected if omitted)")
    parser.add_argument("--slug", type=str, default=None, help="Optional Kaggle kernel slug")
    parser.add_argument("--n5k-samples", type=int, default=700, help="Nutrition5k weighed anchor samples")
    parser.add_argument("--indian-samples", type=int, default=2000, help="Single-dish Indian food samples")
    parser.add_argument("--thali-samples", type=int, default=400, help="Multi-dish Indian thali samples (SOHL)")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs to train")
    parser.add_argument("--max-steps", type=int, default=-1, help="Cap max steps (e.g., 800 for ~4h Kaggle run)")
    parser.add_argument("--eval-samples", type=int, default=60, help="Held-out val meals benchmarked before & after")
    parser.add_argument("--staging-dir", type=Path, default=Path("/tmp/nutri_edge_kaggle_kernel"), help="Staging dir")
    parser.add_argument("--public", action="store_true", help="Make the Kaggle kernel public instead of private")
    parser.add_argument("--push", action="store_true", help="Run `kaggle kernels push` immediately after staging")
    args = parser.parse_args()

    username = args.username or detect_kaggle_username()
    if not username:
        raise SystemExit(
            "Could not detect Kaggle username. Pass --username <your_kaggle_username> "
            "or set KAGGLE_USERNAME / ~/.kaggle/kaggle.json."
        )

    if args.staging_dir.exists():
        shutil.rmtree(args.staging_dir)

    bundle_dir = prepare_kernel_bundle(
        staging_dir=args.staging_dir,
        username=username,
        tier=args.tier,
        n5k_samples=args.n5k_samples,
        indian_samples=args.indian_samples,
        thali_samples=args.thali_samples,
        epochs=args.epochs,
        max_steps=args.max_steps,
        eval_samples=args.eval_samples,
        slug=args.slug,
        is_private=not args.public,
    )
    print(f"[Staged] Kaggle GPU kernel ready at: {bundle_dir}")
    print((bundle_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

    if args.push:
        cmd = ["kaggle", "kernels", "push", "-p", str(bundle_dir)]
        print("[Push] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        kernel_id = json.loads((bundle_dir / "kernel-metadata.json").read_text())["id"]
        print(f"[Launched] Check status anytime with: kaggle kernels status {kernel_id}")


if __name__ == "__main__":
    main()
