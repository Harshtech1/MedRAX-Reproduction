"""Download the Hugging Face weights behind the MedRAX tools and record their revisions.

Writes repro/evidence/model_revisions.json: repo id -> commit SHA actually downloaded.
Usage: .venv/bin/python repro/download_models.py [--model-dir ~/models/medrax]
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

# Repos loaded by the six paper tools (directly or via trust_remote_code / nested loaders).
REPOS = [
    "IAMJB/chexpert-mimic-cxr-findings-baseline",        # ChestXRayReportGeneratorTool
    "IAMJB/chexpert-mimic-cxr-impression-baseline",      # ChestXRayReportGeneratorTool
    "StanfordAIMI/CheXagent-2-3b",                       # XRayVQATool
    "StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli",  # loaded by CheXagent remote code
    "openai/clip-vit-large-patch14-336",                 # LLaVA-Med vision tower
    "microsoft/llava-med-v1.5-mistral-7b",               # LlavaMedTool
    "microsoft/maira-2",                                 # XRayPhraseGroundingTool
]

# Skip framework duplicates we never load.
IGNORE = ["*.msgpack", "*.h5", "*.ot", "*.onnx", "flax_model*", "tf_model*", "rust_model*"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path,
                   default=Path(os.getenv("MEDRAX_MODEL_DIR", Path.home() / "models" / "medrax")))
    args = p.parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    out_file = ROOT / "repro" / "evidence" / "model_revisions.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(out_file.read_text()) if out_file.exists() else {}

    for repo in REPOS:
        sha = api.model_info(repo).sha
        print(f"==> {repo} @ {sha}", flush=True)
        path = snapshot_download(repo, revision=sha, cache_dir=str(args.model_dir),
                                 ignore_patterns=IGNORE)
        # Downloading by SHA does not write refs/main, so offline loads of "main" (what the
        # tools request) would fail. Point main at the exact revision recorded here.
        refs = args.model_dir / f"models--{repo.replace('/', '--')}" / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(sha)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        record[repo] = {
            "revision": sha,
            "local_path": path,
            "size_gib": round(size / 2**30, 2),
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        }
        out_file.write_text(json.dumps(record, indent=2))
        print(f"    done: {record[repo]['size_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
