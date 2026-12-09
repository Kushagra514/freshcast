#!/usr/bin/env bash
# Download FreshRetailNet-50K (Dingdong, CC BY 4.0) from Hugging Face (~115 MB).
set -euo pipefail
mkdir -p data/raw
base=https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data
for f in train eval; do
  curl -sSfL -o "data/raw/$f.parquet" "$base/$f.parquet"
done
ls -la data/raw
