#!/bin/bash
# Full ChestAgentBench run (2,500 questions): MedRAX and Gemini-alone, gemini-3.5-flash.
# Resume: pass the existing run folders as $1 (MedRAX) and $2 (alone).
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=$HOME/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=$HOME/models/medrax MPLBACKEND=Agg
C=experiments/ace_medrax/configs/gemini.json
SET=(medrax.model='"gemini-3.5-flash"' ace.test_workers=4)
mkdir -p repro/logs
.venv/bin/python repro/llm_baseline.py --config $C --set "${SET[@]}" --label full-alone-gemini-3.5-flash \
    ${2:+--out-dir "$2"} > repro/logs/full-alone.log 2>&1 &
.venv/bin/python -m experiments.ace_medrax.run --mode eval --config $C --set "${SET[@]}" \
    --label full-medrax-gemini-3.5-flash ${1:+--out-dir "$1"} > repro/logs/full-medrax.log 2>&1
wait
