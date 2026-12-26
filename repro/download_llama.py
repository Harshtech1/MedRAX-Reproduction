"""Download the 4-bit Llama-3.2-90B-Vision checkpoint by commit SHA (safetensors only)."""
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

REPO = "unsloth/Llama-3.2-90B-Vision-Instruct-bnb-4bit"
sha = HfApi().model_info(REPO).sha
print("revision", sha, flush=True)
path = snapshot_download(REPO, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md"], max_workers=4)
ref = Path(path).parents[1] / "refs" / "main"
ref.parent.mkdir(exist_ok=True)
ref.write_text(sha)
out = Path(__file__).parent / "evidence" / "llama_revision.json"
out.write_text(json.dumps({"repo": REPO, "revision": sha, "note": "4-bit (nf4) copy of meta-llama/Llama-3.2-90B-Vision-Instruct"}, indent=2))
print("DONE", path, flush=True)
