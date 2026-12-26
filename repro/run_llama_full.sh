#!/bin/bash
# Full Llama-3.2-90B (4-bit) baseline: the authors' order (text, then images), then images first.
# Safe to restart: questions already answered are skipped.
set -e
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=$HOME/models/medrax HF_HUB_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
B=repro/runs/20261226_full-llama-3.2-90b-4bit
[ "$(cat $B-text-first/predictions.jsonl 2>/dev/null | wc -l)" -ge 2499 ] ||
  .venv/bin/python repro/llama_baseline.py --label full-llama-text-first --out-dir $B-text-first
.venv/bin/python repro/llama_baseline.py --label full-llama-images-first --images-first --out-dir $B-images-first
echo ALL_DONE
