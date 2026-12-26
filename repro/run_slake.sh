#!/bin/bash
# SLAKE (paper Table 4): Gemini alone and MedRAX, same 114 questions. Then resumes the Llama check.
# Questions that failed on an API error are asked again (up to 4 passes); step-limit failures are kept.
cd "$(dirname "$0")/.."
export HF_HUB_CACHE=$HOME/models/medrax MEDRAX_MODEL_DIR=$HOME/models/medrax HF_HUB_OFFLINE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
run() {
  local out=repro/runs/20261226_slake-$1-gemini-3.5-flash
  for pass in 1 2 3 4; do
    .venv/bin/python repro/slake_eval.py --system "$1" --config experiments/ace_medrax/configs/gemini.json \
      --set 'medrax.model="gemini-3.5-flash"' --label "slake-$1-gemini-3.5-flash" --out-dir "$out"
    .venv/bin/python - "$out/predictions.jsonl" "$pass" <<'P' && break
import json, sys
path, last = sys.argv[1], sys.argv[2] == "4"
rows = [json.loads(l) for l in open(path)]
keep = [r for r in rows if not r["error"] or "GraphRecursionError" in r["error"]]
print(f"valid {len(keep)}/114")
if len(keep) == 114 or last:
    sys.exit(0)
open(path, "w").write("".join(json.dumps(r) + "\n" for r in keep))
sys.exit(1)
P
    sleep 60
  done
}
run alone & run medrax; wait
echo SLAKE_DONE
