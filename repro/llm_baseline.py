"""LLM-alone baseline on ChestAgentBench (the paper's "GPT-4o" column, Table 1).

Same controller LLM, data, split, grading and output format as the MedRAX run
(`experiments/ace_medrax/run.py --mode eval`), but no agent and no tools: one direct call
with the authors' baseline prompt from `experiments/benchmark_gpt4o.py`:

    system: "You are a medical imaging expert. Provide only the letter corresponding to your
             answer choice (A/B/C/D/E/F)."
    user:   "Given the following medical case:\\nPlease answer this multiple choice question:\\n
             {question}\\nBase your answer only on the provided images and case information."
            + the question's images

As in the paper, unclear answers and errors are retried up to 3 times; answers that remain
invalid are graded incorrect.

Usage (repository root):
    .venv/bin/python repro/llm_baseline.py --config experiments/ace_medrax/configs/gemini.json \\
        --label gemini-alone [--set split_file=...] [--out-dir <run dir to resume>]
"""

import argparse
import json
import os

# Tools draw figures from worker threads; a GUI backend (tkagg is the default on machines with
# a display) aborts the process with "Tcl_AsyncDelete: async handler deleted by the wrong
# thread". Use the non-interactive backend before anything imports matplotlib.
if not os.environ.get("MPLBACKEND"):
    os.environ["MPLBACKEND"] = "Agg"
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from experiments.ace_medrax.data import (  # noqa: E402
    ChestAgentBenchProcessor,
    extract_letter,
    load_metadata,
    load_or_create_splits,
    rows_for_cases,
)
from experiments.ace_medrax.evaluate import evaluate  # noqa: E402
from experiments.ace_medrax.generator import encode_image_as_data_url  # noqa: E402
from experiments.ace_medrax.run import (  # noqa: E402
    DEFAULT_CONFIG,
    deep_update,
    load_config,
    parse_set_overrides,
)
from medrax.llm import build_controller_llm, message_text  # noqa: E402

SYSTEM_PROMPT = (
    "You are a medical imaging expert. Provide only the letter corresponding to your answer "
    "choice (A/B/C/D/E/F)."
)
MAX_ATTEMPTS = 3


_FINAL_LINE_RE = re.compile(r"^(?:(?:final\s+)?answer\s*[:\-]?\s*)?\(?([A-F])\)?\.?$", re.IGNORECASE)


def pick_letter(text: str) -> str:
    """The model's final A-F choice.

    GPT-4o answered with the bare letter as instructed. Gemini often reasons first and puts the
    letter on its own last line ("...\\n\\nC"), which `extract_letter` (start-of-text or
    "answer is X" patterns) misses, and its whole-text search can catch an option mentioned
    earlier in the reasoning. So: if the last non-empty line, with markdown emphasis removed,
    is a lone letter (optionally "Answer: C", "(C)", "**C**"), use it; otherwise fall back
    to `extract_letter` on the whole text.
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"[*_`]", "", lines[-1]).strip()
        m = _FINAL_LINE_RE.match(last)
        if m:
            return m.group(1).upper()
    return extract_letter(text)


def user_prompt(question: str) -> str:
    return (
        "Given the following medical case:\n"
        "Please answer this multiple choice question:\n"
        f"{question}\n"
        "Base your answer only on the provided images and case information."
    )


class DirectLLMGenerator:
    """Drop-in replacement for MedRAXGenerator: one direct LLM call, no tools."""

    def __init__(self, llm, model_name: str, run_log_path: Optional[str] = None):
        self.llm = llm
        self.model = model_name
        self.run_log_path = run_log_path

    def generate(self, question: str, playbook: str, context: str = "",
                 reflection: str = "(empty)", call_id: str = "gen",
                 **_: Any) -> Tuple[str, List[str], Dict[str, Any]]:
        meta = json.loads(context) if context else {}
        image_paths = meta.get("image_paths", [])
        content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt(question)}]
        content += [{"type": "image_url", "image_url": {"url": encode_image_as_data_url(p)}}
                    for p in image_paths]
        messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=content)]

        start = time.time()
        attempts, text, error, usage = [], "", None, []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                reply = self.llm.invoke(messages)
                text = message_text(reply).strip()
                usage.append(getattr(reply, "usage_metadata", None))
                error = None
            except Exception as exc:  # noqa: BLE001 - retried, then recorded
                text, error = "", f"{type(exc).__name__}: {exc}"
            attempts.append({"attempt": attempt, "text": text, "error": error})
            if pick_letter(text):
                break

        duration = time.time() - start
        if self.run_log_path:
            with open(self.run_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "call_id": call_id, "case_id": meta.get("case_id"),
                    "question_id": meta.get("question_id"), "model": self.model,
                    "timestamp": datetime.now().isoformat(), "duration": round(duration, 2),
                    "attempts": attempts, "usage": usage,
                }, default=str) + "\n")

        letter = pick_letter(text)
        # final_answer carries the picked letter; the full text stays in agent_runs.jsonl.
        response = f"{text}\n\nFINAL: " + json.dumps({"final_answer": letter, "bullet_ids": []})
        call_info = {"role": "generator", "call_id": call_id, "model": self.model,
                     "total_time": duration, "num_tool_calls": 0,
                     "error": error if not letter else None}
        return response, [], call_info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--label", default="llm-alone")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--out-dir", help="Reuse an existing run folder to resume")
    args = p.parse_args()

    os.chdir(ROOT)
    load_dotenv()
    config = deep_update(load_config(args.config), parse_set_overrides(args.set))
    m = config["medrax"]

    rows = load_metadata(config["data_dir"])
    s = config["split"]
    splits = load_or_create_splits(config["split_file"], rows, s["n_train_cases"],
                                   s["n_val_cases"], s["seed"])
    processor = ChestAgentBenchProcessor(config["data_dir"], **config["data"])
    samples = processor.process_task_data(rows_for_cases(rows, splits["test"]))
    if args.max_samples:
        samples = samples[: args.max_samples]

    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.label).strip("-")
    out_dir = args.out_dir or os.path.join(
        config["save_dir"], f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{label}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "label": label, "config": config,
                   "baseline": {"system_prompt": SYSTEM_PROMPT,
                                "user_prompt_template": user_prompt("{question}"),
                                "max_attempts": MAX_ATTEMPTS}}, f, indent=2)
    print(f"Output folder: {out_dir}")

    llm = build_controller_llm(m.get("provider", "openai"), m["model"], m["temperature"],
                               m["top_p"], vertexai=m.get("vertexai"),
                               max_retries=m.get("max_retries", 6))
    print(f"Baseline LLM: provider={m.get('provider', 'openai')} model={m['model']}")
    generator = DirectLLMGenerator(llm, m["model"],
                                   run_log_path=os.path.join(out_dir, "agent_runs.jsonl"))
    evaluate(generator, processor, samples, playbook="", out_dir=out_dir, run_label=label,
             workers=config["ace"]["test_workers"])


if __name__ == "__main__":
    main()
