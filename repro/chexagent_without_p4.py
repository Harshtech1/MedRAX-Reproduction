"""CheXagent baseline WITHOUT fix P4 (image prefill), i.e. as the authors' script behaves here.

Same prompts, data, decoding and grading as `local_baseline.py --model chexagent`; the only
difference is that the P4 patch is disabled, so CheXagent never encodes its images. Comparing
the two runs measures how much P4 matters. Takes the same arguments as local_baseline.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro")]

import medrax.tools.xray_vqa as xray_vqa  # noqa: E402

xray_vqa._enable_chexagent_image_prefill = lambda model: print("P4 DISABLED: images are not encoded")

import local_baseline  # noqa: E402

if __name__ == "__main__":
    local_baseline.main()
