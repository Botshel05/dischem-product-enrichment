#!/usr/bin/env bash
# Full inference pipeline (v3, the selected submission). Runs on one GPU in ~85 min (Kaggle T4, 16 GB).
#   ./run_pipeline.sh <data_folder> [images_folder] [out.csv]
# data_folder must contain Test_Masked.csv, template_input.csv, template.csv, unlabelled_data.csv, image_mapping.xlsx
set -euo pipefail
DATA="$(cd "${1:?usage: run_pipeline.sh <data_folder> [images_folder] [out.csv]}" && pwd)"
IMAGES="${2:-$DATA}"
OUT="${3:-submission.csv}"
export DISCHEM_DATA="$DATA"
SRC="$(cd "$(dirname "$0")/src" && pwd)"
WORK="$(mktemp -d)"
START=$(date +%s)

# 1. read pack photos (only products with no description)
python "$SRC/vision_stage.py" --input "$DATA/Test_Masked.csv" --images "$IMAGES" --out "$WORK/vision_test.jsonl" --only-no-desc
# 2. plain run: every product, record text only
python "$SRC/llm_stage.py" --input "$DATA/Test_Masked.csv" --out "$WORK/plain_test.csv" --no-siblings
# 3. rich run: products with no description, with pack photos + same-range catalogue products
python "$SRC/llm_stage.py" --input "$DATA/Test_Masked.csv" --out "$WORK/rich_test.csv" --vision "$WORK/vision_test.jsonl" --only-no-desc
# 4. combine (field choices measured on the local validation set)
python "$SRC/combine.py" "$DATA/Test_Masked.csv" "$WORK/plain_test.csv" "$WORK/rich_test.csv" "$OUT"

echo "TOTAL PIPELINE TIME: $(( ($(date +%s) - START) / 60 )) min (limit 180)"
echo "wrote $OUT"
