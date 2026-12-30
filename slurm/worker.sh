#!/bin/bash
#SBATCH -t 2:00:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --requeue
# Example worker. Any number of copies can run at once: blocks of scenes are claimed through lock files.
# usage: sbatch [partition and GPU options] slurm/worker.sh ROOT MODEL BACKEND
#   e.g. sbatch -p cpu            slurm/worker.sh /path/to/root Qwen3-0.6B hf
#        sbatch -p gpu --gres=gpu:1 slurm/worker.sh /path/to/root Qwen3-4B  vllm
set -euo pipefail
ROOT=$1 MODEL=$2 BACKEND=$3
export ASCII_VLA_DIAG=$ROOT/data/diag/diagnostics TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0  # needed when CUDA is initialised before vLLM starts
. "$ROOT/venv/bin/activate"
python -u code/run_eval.py --root "$ROOT" --tag main --fmt multi --shard 50 --bs 8 --models "$MODEL" --backend "$BACKEND"
