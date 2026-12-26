#!/bin/bash
# 20-question Llama test: waits for LLaVA-Med and the download, so only one GPU job runs at a time.
cd "$(dirname "$0")/.."
while systemctl --user is-active -q llavamed-followup || systemctl --user is-active -q llama-download; do sleep 20; done
grep -q '^DONE' repro/logs/llama-download.log || { echo "download did not finish"; exit 1; }
export HF_HUB_CACHE=$HOME/models/medrax HF_HUB_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
B=repro/runs/20261226_test20-llama-3.2-90b-4bit
.venv/bin/python repro/llama_baseline.py --max-samples 20 --label test20-llama-text-first --out-dir $B-text-first
.venv/bin/python repro/llama_baseline.py --max-samples 20 --label test20-llama-images-first --images-first --out-dir $B-images-first
