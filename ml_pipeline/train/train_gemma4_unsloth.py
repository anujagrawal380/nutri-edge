"""
Unsloth QLoRA Fine-Tuning Script for Gemma 4 E4B (8 GB+ phones) & E2B (6 GB phones).

Designed for free Kaggle Notebooks (2x T4, 30 hrs/week), Google Colab (1x T4 15 GB),
or single-GPU cloud instances (L4 / RTX 3090 / A100).

Usage:
  # Dry-run data & conversation validation (CPU safe)
  python ml_pipeline/train/train_gemma4_unsloth.py \
      --tier e4b --train-jsonl data/processed/train.jsonl --dry-run

  # Stage 1 QLoRA training on Free T4 (vision layers frozen, ~10 GB VRAM for E4B)
  python ml_pipeline/train/train_gemma4_unsloth.py \
      --tier e4b \
      --train-jsonl data/processed/train.jsonl \
      --val-jsonl data/processed/val.jsonl \
      --output-dir checkpoints/gemma4_e4b_indian_v1 \
      --epochs 3

  # Train E2B companion tier for 6 GB phones (~8 GB VRAM)
  python ml_pipeline/train/train_gemma4_unsloth.py \
      --tier e2b \
      --train-jsonl data/processed/train.jsonl \
      --val-jsonl data/processed/val.jsonl \
      --output-dir checkpoints/gemma4_e2b_indian_v1 \
      --epochs 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_pipeline.schema import build_gemma4_conversation  # noqa: E402


MODEL_TIERS = {
    "e4b": "unsloth/gemma-4-E4B-it",
    "e2b": "unsloth/gemma-4-E2B-it",
}


def load_resized_rgb(image_path: str | Path, max_side: int = 512) -> Image.Image:
    """Load RGB image and downscale preserving aspect ratio so visual tokens stay mobile-consistent."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def load_conversations_jsonl(
    jsonl_path: Path,
    max_image_side: int = 512,
    image_base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert prepared meal JSONL into Unsloth Gemma 4 multimodal conversation samples."""
    samples: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            img_path = Path(rec["image_path"])
            if not img_path.is_absolute() and image_base_dir is not None:
                img_path = image_base_dir / img_path
            if not img_path.exists():
                raise FileNotFoundError(f"{jsonl_path}:{line_num} missing image: {img_path}")
            image_obj = load_resized_rgb(img_path, max_side=max_image_side)
            convo = build_gemma4_conversation(
                image_ref=image_obj,
                target_json=rec["target"],
                depth_hint=rec.get("depth_hint"),
                voice_note=rec.get("voice_note"),
            )
            samples.append(convo)
    return samples


def train(args: argparse.Namespace) -> None:
    model_name = args.model_name or MODEL_TIERS[args.tier]
    print(f"[Config] Tier={args.tier} | Model={model_name} | VisionLoRA={args.finetune_vision}")

    train_dataset = load_conversations_jsonl(
        args.train_jsonl,
        max_image_side=args.max_image_side,
        image_base_dir=args.image_base_dir,
    )
    print(f"[Data] Loaded {len(train_dataset)} training conversations from {args.train_jsonl}")

    eval_dataset = None
    if args.val_jsonl and args.val_jsonl.exists():
        eval_dataset = load_conversations_jsonl(
            args.val_jsonl,
            max_image_side=args.max_image_side,
            image_base_dir=args.image_base_dir,
        )
        print(f"[Data] Loaded {len(eval_dataset)} validation conversations from {args.val_jsonl}")

    if args.dry_run:
        sample = train_dataset[0]["messages"]
        print("[Dry-Run] Verified first conversation roles:", [m["role"] for m in sample])
        print("[Dry-Run] First user content types:", [c["type"] for c in sample[1]["content"]])
        assert sample[1]["content"][0]["type"] == "image", "Gemma 4 requires image before text!"
        print("[Dry-Run] Assistant target sample:", sample[2]["content"][0]["text"][:220], "...")
        print("[Dry-Run] Passed successfully (no GPU invoked).")
        return

    # Import GPU training dependencies lazily so --dry-run works on CPU dev machines
    import torch
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel, get_chat_template
    from unsloth.trainer import UnslothVisionDataCollator

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. Run this script on Kaggle (T4), Google Colab (T4/L4/A100), "
            "or a CUDA GPU VM. Pass --dry-run to validate data locally on CPU."
        )

    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"[GPU] {torch.cuda.get_device_name(0)} | bf16={use_bf16}")

    model, processor = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=not args.full_16bit_lora,
        use_gradient_checkpointing="unsloth",
        device_map={"": 0},
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision,  # Keep False in Stage 1 for clean LiteRT-LM export
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
        target_modules="all-linear",
    )

    # Non-thinking Gemma 4 template keeps mobile JSON generation fast and deterministic
    processor = get_chat_template(processor, "gemma-4")

    FastVisionModel.for_training(model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=0.3,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset else "no",
        seed=args.seed,
        report_to=args.report_to,
        # Required by Unsloth Vision SFTTrainer
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=args.max_length,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=processor.tokenizer,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_args,
    )

    print("[Train] Starting QLoRA fine-tuning (initial Gemma 4 multimodal loss ~13-15 is normal)...")
    stats = trainer.train()
    print("[Train] Completed:", stats.metrics)

    lora_dir = output_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))
    print(f"[Save] Saved LoRA adapter + processor to {lora_dir}")

    if args.merge_16bit:
        merged_dir = output_dir / "merged_16bit"
        print(f"[Merge] Merging LoRA weights to 16-bit SafeTensors at {merged_dir} (for LiteRT-LM export)...")
        model.save_pretrained_merged(str(merged_dir), processor, save_method="merged_16bit")
        print(f"[Merge] Done: {merged_dir}")

    if args.export_gguf:
        gguf_dir = output_dir / "gguf_q4_k_m"
        print(f"[GGUF] Exporting Q4_K_M GGUF for quick desktop/llama.cpp sanity testing to {gguf_dir}...")
        model.save_pretrained_gguf(str(gguf_dir), processor, quantization_method="q4_k_m")
        print(f"[GGUF] Done: {gguf_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E4B/E2B for Indian meal extraction")
    parser.add_argument("--tier", choices=["e4b", "e2b"], default="e4b", help="Target mobile model tier")
    parser.add_argument("--model-name", type=str, default=None, help="Optional custom HF checkpoint override")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="Prepared train.jsonl path")
    parser.add_argument("--val-jsonl", type=Path, default=None, help="Prepared val.jsonl path")
    parser.add_argument("--image-base-dir", type=Path, default=None, help="Optional base dir for relative image paths")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/gemma4_e4b_indian"), help="Output directory")
    parser.add_argument("--max-image-side", type=int, default=512, help="Max image width/height in pixels")
    parser.add_argument("--max-length", type=int, default=2048, help="Max token sequence length")
    parser.add_argument("--epochs", type=float, default=3.0, help="Training epochs")
    parser.add_argument("--max-steps", type=int, default=-1, help="Override max steps (>0 for smoke tests)")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size (1 for T4 15GB)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Learning rate (1.5e-4 for E4B, 2e-4 for E2B)")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (>= r)")
    parser.add_argument("--finetune-vision", action="store_true", help="Enable Stage 2 vision encoder LoRA")
    parser.add_argument("--full-16bit-lora", action="store_true", help="Use 16-bit LoRA instead of 4-bit QLoRA (needs 24GB+ VRAM)")
    parser.add_argument("--merge-16bit", action="store_true", help="Save merged 16-bit SafeTensors after training")
    parser.add_argument("--export-gguf", action="store_true", help="Also export Q4_K_M GGUF for quick testing")
    parser.add_argument("--report-to", type=str, default="none", help="Logger: none, wandb, tensorboard")
    parser.add_argument("--seed", type=int, default=3407, help="Random seed")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & prompt formatting on CPU without GPU")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
