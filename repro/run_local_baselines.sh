#!/bin/bash
# Full ChestAgentBench local baselines (paper Table 1), one after the other. No API calls.
# Re-running this script resumes: finished questions are skipped.
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=$HOME/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=$HOME/models/medrax MPLBACKEND=Agg PYTHONUNBUFFERED=1
C=experiments/ace_medrax/configs/gemini.json
rc=0
for m in chexagent llavamed; do
  .venv/bin/python repro/local_baseline.py --model $m --config $C --label full-$m-alone \
    --out-dir repro/runs/20261226_002824_full-$m-alone >> repro/logs/full-$m.log 2>&1 || rc=1
done
exit $rc
