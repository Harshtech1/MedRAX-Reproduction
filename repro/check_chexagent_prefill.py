"""Evidence for fix P4: CheXagent ignores its images unless the empty-cache prefill is handled.

Loads CheXagent once and asks the same questions about four ChestAgentBench X-rays, first with
the original generation path (fix removed) and then with the fix. For each query it counts calls
to CheXagent's image encoder (`visual.encode`) and records the answer.

Usage (repository root): HF_HUB_CACHE=~/models/medrax HF_HUB_OFFLINE=1 \
    .venv/bin/python repro/check_chexagent_prefill.py
Writes repro/evidence/chexagent_image_prefill.json.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import build_tools  # noqa: E402
from repro.smoke_tools import DEFAULT_DATA_DIR, environment  # noqa: E402

IMAGES = {
    "figures/11583/figure_1.jpg": "bilateral nodular infiltrates with cavitation",
    "figures/10698/figure_1.jpg": "large mass at the lower thoracic wall (fibrous tumour)",
    "figures/6399/figure_1.jpg": "bilateral perihilar fine reticular infiltrates (PCP)",
    "figures/1767/figure_4.jpg": "mediastinal air",
}
PROMPTS = ["Describe the findings in this chest X-ray.", "Are there pulmonary nodules?"]


def main() -> None:
    data_dir = Path(os.getenv("CHESTAGENTBENCH_DIR", DEFAULT_DATA_DIR))
    model_dir = os.getenv("MEDRAX_MODEL_DIR", str(Path.home() / "models" / "medrax"))
    tool = build_tools(["XRayVQATool"], model_dir=model_dir)["XRayVQATool"]

    inner = tool.model.model
    patched_forward = inner.forward
    unpatched_forward = inner.__class__.forward.__get__(inner)  # original remote-code forward

    calls = {"n": 0}
    original_encode = inner.visual.encode

    def counting_encode(*args, **kwargs):
        calls["n"] += 1
        return original_encode(*args, **kwargs)

    inner.visual.encode = counting_encode

    results = {}
    for label, forward in (("without_fix", unpatched_forward), ("with_fix", patched_forward)):
        inner.forward = forward
        rows = []
        for image, finding in IMAGES.items():
            for prompt in PROMPTS:
                before = calls["n"]
                out, _ = tool.invoke({"image_paths": [str(data_dir / image)], "prompt": prompt})
                rows.append({
                    "image": image,
                    "reference_finding": finding,
                    "prompt": prompt,
                    "encode_calls": calls["n"] - before,
                    "response": out.get("response", out.get("error")),
                })
                print(f"[{label}] {image} | {prompt} | encode={rows[-1]['encode_calls']} | "
                      f"{str(rows[-1]['response'])[:120]}", flush=True)
        results[label] = rows
    inner.forward = patched_forward

    record = {"environment": environment(), "results": results}
    out_file = ROOT / "repro" / "evidence" / "chexagent_image_prefill.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(record, indent=2))
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
