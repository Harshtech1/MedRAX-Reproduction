#!/bin/bash
# Last job: starts when medrax-queue has ended, or when its free GPU jobs are complete and it is
# only waiting for Gemini Flash. No API cost. Re-running resumes.
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=$HOME/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=$HOME/models/medrax MPLBACKEND=Agg PYTHONUNBUFFERED=1
n() { [ -f "$1/predictions.jsonl" ] && wc -l < "$1/predictions.jsonl" || echo 0; }
while systemctl --user is-active -q medrax-queue; do
  if [ "$(n repro/runs/20261226_002824_full-llavamed-alone)" -ge 2499 ] &&
     [ "$(n repro/runs/20261226_full-chexagent-without-p4)" -ge 2499 ] &&
     ! pgrep -f 'experiments.ace_medrax.run' >/dev/null; then break; fi
  sleep 60
done
echo "$(date) starting full LLaVA-Med with instruction"
exec .venv/bin/python repro/llavamed_with_instruction.py --model llavamed \
  --config experiments/ace_medrax/configs/gemini.json --label full-llavamed-with-instruction \
  --out-dir repro/runs/20261226_full-llavamed-with-instruction
