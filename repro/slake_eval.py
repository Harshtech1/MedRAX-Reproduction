"""SLAKE VQA evaluation (paper Table 4): 114 close-ended English chest X-ray questions.

Filter (paper Sec. 5.2, after M4CXR): SLAKE test.json rows with q_lang == "en",
modality == "X-Ray", answer_type == "CLOSED". This gives 114 questions on 30 images.

Metrics (paper): accuracy = exact match of the answer with the ground truth; recall = proportion
of ground-truth words present in the generated answer. Both are computed after lower-casing and
removing punctuation.

Systems:
  medrax  the MedRAX agent (same runner, tools and controller as the ChestAgentBench run). Only
          the answer format changes: a short answer instead of an A-F letter.
  alone   the controller LLM alone, one direct call (extra control; the paper copies its
          baseline rows from M4CXR).

Usage (repository root):
    export HF_HUB_CACHE=~/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=~/models/medrax
    .venv/bin/python repro/slake_eval.py --system medrax --config experiments/ace_medrax/configs/gemini.json \\
        --set medrax.model='"gemini-3.5-flash"' --label slake-medrax [--max-samples 5] [--out-dir <resume>]
"""

import argparse
import json
import os
import re
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

if not os.environ.get("MPLBACKEND"):
    os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

import experiments.ace_medrax.generator as gen_module  # noqa: E402
from experiments.ace_medrax.generator import encode_image_as_data_url, parse_final_json  # noqa: E402
from experiments.ace_medrax.run import (  # noqa: E402
    DEFAULT_CONFIG, build_generator, deep_update, load_config, parse_set_overrides,
)
from medrax.llm import build_controller_llm, message_text  # noqa: E402

DEFAULT_SLAKE_DIR = Path.home() / "data" / "slake"

# MedRAX: only the answer format changes; TASK_INSTRUCTIONS stays as in the paper's notebook.
SHORT_ANSWER_FORMAT = (
    "When you are done, end your response with a JSON object on its own line, in exactly this "
    'format:\n{"final_answer": "<the answer as a single word or short phrase, e.g. Yes, No, '
    'Left Lung>", "bullet_ids": []}'
)
SHORT_FOLLOWUP = (
    'Respond with only the JSON object {"final_answer": "<single word or short phrase>", '
    '"bullet_ids": []} and nothing else.'
)
ALONE_SYSTEM = ("You are a medical imaging expert. Answer the question about the image with a "
                "single word or short phrase only.")


def load_samples(slake_dir: Path) -> list:
    rows = json.load(open(slake_dir / "test.json"))
    sel = [r for r in rows if r["q_lang"] == "en" and r["modality"] == "X-Ray"
           and r["answer_type"] == "CLOSED"]
    return [{"qid": r["qid"], "question": r["question"], "answer": r["answer"],
             "image": str(slake_dir / "imgs" / r["img_name"]), "content_type": r["content_type"]}
            for r in sel]


def normalize(text: str) -> str:
    text = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def score(pred: str, gold: str) -> tuple:
    p, g = normalize(pred), normalize(gold)
    gold_words = g.split()
    recall = sum(w in p.split() for w in gold_words) / len(gold_words) if gold_words else 0.0
    return p == g, recall


class AloneAnswerer:
    def __init__(self, llm):
        self.llm = llm

    def answer(self, sample: dict) -> tuple:
        msgs = [SystemMessage(content=ALONE_SYSTEM), HumanMessage(content=[
            {"type": "text", "text": sample["question"]},
            {"type": "image_url", "image_url": {"url": encode_image_as_data_url(sample["image"])}}])]
        text = message_text(self.llm.invoke(msgs)).strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return (lines[-1] if lines else ""), text, None


class MedRAXAnswerer:
    def __init__(self, generator):
        self.generator = generator

    def answer(self, sample: dict) -> tuple:
        response, _, info = self.generator.generate(
            question=sample["question"], playbook="",
            context=json.dumps({"image_paths": [sample["image"]], "question_id": sample["qid"]}),
            call_id=f"slake_{sample['qid']}")
        parsed = parse_final_json(response.split("FINAL:")[-1]) or {}
        return str(parsed.get("final_answer", "")).strip(), response, info.get("error")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["medrax", "alone"], required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--slake-dir", type=Path, default=DEFAULT_SLAKE_DIR)
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    os.chdir(ROOT)
    load_dotenv()
    config = deep_update(load_config(args.config), parse_set_overrides(args.set))
    m = config["medrax"]
    samples = load_samples(args.slake_dir)[: args.max_samples]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.label or f"slake-{args.system}-{m['model']}")
    out_dir = Path(args.out_dir or Path(config["save_dir"]) / f"{datetime.now():%Y%m%d_%H%M%S}_{label}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()}, "label": label, "config": config,
        "slake": {"n_questions": len(samples), "answer_format": SHORT_ANSWER_FORMAT,
                  "alone_system_prompt": ALONE_SYSTEM}}, indent=2))

    if args.system == "medrax":
        gen_module.ANSWER_FORMAT_INSTRUCTIONS = SHORT_ANSWER_FORMAT
        gen_module.FOLLOWUP_PROMPT = SHORT_FOLLOWUP
        answerer = MedRAXAnswerer(build_generator(config, str(out_dir / "agent_runs.jsonl")))
    else:
        answerer = AloneAnswerer(build_controller_llm(
            m.get("provider", "openai"), m["model"], m["temperature"], m["top_p"],
            vertexai=m.get("vertexai"), max_retries=m.get("max_retries", 6)))

    pred_path = out_dir / "predictions.jsonl"
    done = {json.loads(l)["qid"] for l in pred_path.open()} if pred_path.exists() else set()
    todo = [s for s in samples if s["qid"] not in done]
    print(f"{label}: {len(todo)} to run ({len(done)} done) -> {pred_path}")
    lock = threading.Lock()

    def run(sample: dict) -> None:
        try:
            pred, raw, err = answerer.answer(sample)
        except Exception as exc:  # noqa: BLE001
            pred, raw, err = "", "", f"{type(exc).__name__}: {exc}"
        exact, recall = score(pred, sample["answer"])
        rec = {**sample, "prediction": pred, "exact_match": exact, "recall": recall,
               "error": err, "raw": raw[-2000:]}
        with lock, pred_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(max_workers=config["ace"]["test_workers"]) as pool:
        for i, _ in enumerate(as_completed([pool.submit(run, s) for s in todo]), 1):
            if i % 10 == 0:
                print(f"  {i}/{len(todo)}")

    rows = [json.loads(l) for l in pred_path.open()]
    summary = {"label": label, "n": len(rows),
               "accuracy": sum(r["exact_match"] for r in rows) / len(rows),
               "recall": sum(r["recall"] for r in rows) / len(rows),
               "errors": sum(bool(r["error"]) for r in rows),
               "paper_medrax": {"accuracy": 0.9035, "recall": 0.9123}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
