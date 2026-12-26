#!/usr/bin/env bash
set -euo pipefail

# Convert a merged 16-bit fine-tuned Gemma 4 E4B or E2B checkpoint into a mobile .litertlm bundle
# for Flutter (flutter_gemma + flutter_gemma_litertlm).
#
# IMPORTANT HOST REQUIREMENTS:
# - Run this conversion on a Linux machine with >= 48-64 GB RAM (or ample NVMe swap) for E4B.
# - Requires recent litert-torch + ai-edge-quantizer + litert-lm packages.
#
# Usage:
#   ./ml_pipeline/export/export_litertlm.sh e4b checkpoints/gemma4_e4b_indian_v1/merged_16bit exports/gemma4_e4b_indian
#   ./ml_pipeline/export/export_litertlm.sh e2b checkpoints/gemma4_e2b_indian_v1/merged_16bit exports/gemma4_e2b_indian

TIER="${1:-e4b}"
MERGED_MODEL_DIR="${2:?Usage: $0 <e4b|e2b> <merged_16bit_dir> <output_dir>}"
OUTPUT_DIR="${3:?Usage: $0 <e4b|e2b> <merged_16bit_dir> <output_dir>}"

if [[ "$TIER" == "e4b" ]]; then
  TEMPLATE_REPO="litert-community/gemma-4-E4B-it-litert-lm"
elif [[ "$TIER" == "e2b" ]]; then
  TEMPLATE_REPO="litert-community/gemma-4-E2B-it-litert-lm"
else
  echo "Invalid tier: $TIER (expected e4b or e2b)" >&2
  exit 1
fi

TOTAL_MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
echo "[Export] Tier=$TIER | Source=$MERGED_MODEL_DIR | Output=$OUTPUT_DIR | HostRAM=${TOTAL_MEM_GB}GB"
if [[ "$TIER" == "e4b" && "$TOTAL_MEM_GB" -lt 48 ]]; then
  echo "[WARN] Gemma 4 E4B MLIR conversion typically needs 48-64 GB RAM (or swap). Add swap or run on a high-RAM VM if OOM occurs."
fi

mkdir -p "$OUTPUT_DIR"

# Export HF merged checkpoint -> INT4 quantized .litertlm bundle
# Uses minijinja-compatible Gemma 4 chat template from Google's official litert-community repo.
litert-torch export_hf \
  --model="$MERGED_MODEL_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --split_cache \
  --externalize_embedder \
  --prefill_lengths=128,512 \
  --cache_length=4096 \
  --quantization_recipe=dynamic_wi4b32_afp32 \
  --jinja_chat_template_override="$TEMPLATE_REPO"

echo "[Export] Conversion complete. Inspecting bundle sections:"
BUNDLE_PATH=$(find "$OUTPUT_DIR" -maxdepth 2 -name "*.litertlm" | head -n 1)
if [[ -n "$BUNDLE_PATH" ]]; then
  echo "  Bundle: $BUNDLE_PATH ($(du -h "$BUNDLE_PATH" | cut -f1))"
  python3 -c "import litert_lm_builder; litert_lm_builder.peek_litertlm_file('$BUNDLE_PATH')" || true
  echo "[Next] Sanity test locally with:"
  echo "  litert-lm run \"$BUNDLE_PATH\" --prompt='Return valid JSON for 2 wheat rotis and 1 katori dal.'"
else
  echo "[WARN] No .litertlm file found in $OUTPUT_DIR. Check litert-torch logs above." >&2
fi
