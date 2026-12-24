"""Run each MedRAX tool once on a real ChestAgentBench X-ray and record evidence.

Tools are built with the official factory (`main.build_tools`), so construction matches
the benchmark configuration (8-bit LLaVA-Med and MAIRA-2, as in the paper).

Usage (from the repository root):
    .venv/bin/python repro/smoke_tools.py --tools ChestXRayClassifierTool
    .venv/bin/python repro/smoke_tools.py            # all six paper tools, one at a time

Each tool writes repro/evidence/tools/<ToolName>.json. Tools run one after another and are
freed before the next one loads, so a failure in one does not hide the others.
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAPER_TOOLS = [
    "ChestXRayClassifierTool",
    "ChestXRaySegmentationTool",
    "ChestXRayReportGeneratorTool",
    "XRayVQATool",
    "XRayPhraseGroundingTool",
    "LlavaMedTool",
]

DEFAULT_DATA_DIR = ROOT.parent / "MedRAX_Official" / "chest-agent-bench"
DEFAULT_IMAGE = "figures/11583/figure_1.jpg"  # first ChestAgentBench question's frontal CXR
DEFAULT_MODEL_DIR = Path.home() / "models" / "medrax"


def tool_input(name: str, image: str) -> dict:
    question = "Is there evidence of pleural effusion or pulmonary nodules?"
    return {
        "ChestXRayClassifierTool": {"image_path": image},
        "ChestXRaySegmentationTool": {"image_path": image},
        "ChestXRayReportGeneratorTool": {"image_path": image},
        "XRayVQATool": {"image_paths": [image], "prompt": question},
        "XRayPhraseGroundingTool": {"image_path": image, "phrase": "pulmonary nodules"},
        "LlavaMedTool": {"question": question, "image_path": image},
    }[name]


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def environment() -> dict:
    import torch
    import transformers

    env = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": git("rev-parse", "HEAD"),
        # Ignore repro/evidence/: these scripts write their own records there.
        "git_dirty": bool(git("status", "--porcelain", "--", ".", ":(exclude)repro/evidence")),
    }
    for pkg in ("bitsandbytes", "torchxrayvision", "accelerate"):
        try:
            env[pkg] = __import__(pkg).__version__
        except Exception:  # noqa: BLE001
            env[pkg] = None
    return env


def to_jsonable(value, limit: int = 4000):
    try:
        text = json.dumps(value, default=str)
    except Exception:  # noqa: BLE001
        text = json.dumps(str(value))
    if len(text) > limit:
        return {"truncated": True, "length": len(text), "head": text[:limit]}
    return json.loads(text)


def run_one(name: str, image: str, model_dir: Path, temp_dir: Path, out_dir: Path) -> bool:
    import torch
    from main import build_tools

    record = {
        "tool": name,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "image": image,
        "input": tool_input(name, image),
        "model_dir": str(model_dir),
        "environment": environment(),
    }
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tool = None
    try:
        t0 = time.perf_counter()
        tool = build_tools([name], model_dir=str(model_dir), temp_dir=str(temp_dir))[name]
        record["load_seconds"] = round(time.perf_counter() - t0, 2)

        t1 = time.perf_counter()
        output = tool.invoke(record["input"])
        record["run_seconds"] = round(time.perf_counter() - t1, 2)
        record["output"] = to_jsonable(output)
        record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    finally:
        record["peak_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        del tool
        gc.collect()
        torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
    summary = record.get("error") or str(record.get("output"))[:300]
    print(f"[{record['status'].upper()}] {name}  load={record.get('load_seconds')}s "
          f"run={record.get('run_seconds')}s peak={record['peak_gpu_mem_gib']}GiB\n    {summary}")
    return record["status"] == "ok"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tools", nargs="+", default=PAPER_TOOLS, choices=PAPER_TOOLS)
    p.add_argument("--data-dir", type=Path, default=Path(os.getenv("CHESTAGENTBENCH_DIR", DEFAULT_DATA_DIR)))
    p.add_argument("--image", default=DEFAULT_IMAGE, help="Path relative to --data-dir")
    p.add_argument("--model-dir", type=Path, default=Path(os.getenv("MEDRAX_MODEL_DIR", DEFAULT_MODEL_DIR)))
    p.add_argument("--out-dir", type=Path, default=ROOT / "repro" / "evidence" / "tools")
    args = p.parse_args()

    image = str((args.data_dir / args.image).resolve())
    if not os.path.exists(image):
        print(f"Image not found: {image}", file=sys.stderr)
        return 2
    args.model_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = ROOT / "temp"
    temp_dir.mkdir(exist_ok=True)

    results = {t: run_one(t, image, args.model_dir, temp_dir, args.out_dir) for t in args.tools}
    print("\nSummary:", ", ".join(f"{t}={'ok' if ok else 'FAILED'}" for t, ok in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
