#!/bin/bash
# Fetches the authors' release (not redistributed here), adapters and base models into ROOT.
# usage: setup.sh ROOT [MODELS]    MODELS defaults to "Qwen3-0.6B Qwen3-4B"; needs Python 3.12
set -euo pipefail
R=${1:?usage: setup.sh ROOT [MODELS]}; M=${2:-Qwen3-0.6B Qwen3-4B}
mkdir -p "$R"/{data/diag,models/base,models/lora,runs}; cd "$R"
curl -sfL -o data/diagnostics.zip https://huggingface.co/datasets/cccat6/ASCII_Art_VLA/resolve/main/diagnostics.zip
python3 -m zipfile -e data/diagnostics.zip data/diag
python3 -m venv venv; . venv/bin/activate
pip install -q torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==5.2.0 peft==0.18.1 accelerate==1.12.0 numpy==2.3.5 Pillow==12.0.0 pygame==2.6.1 pymunk==6.11.1 PyYAML==6.0.3 safetensors==0.7.0 scipy matplotlib
for m in $M; do
  hf download "Qwen/$m" --local-dir "models/base/$m"
  hf download cccat6/ASCII_Art_VLA --include "$m/stage_20/*" --local-dir models/lora
done
