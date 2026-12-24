"""Compare MedRAX and LLM-alone runs on the same ChestAgentBench questions.

Usage (repository root):
    .venv/bin/python repro/analyze_pilot.py --runs repro/runs/*_pilot-* [--out repro/PILOT_REPORT.md]

For each run: accuracy overall and per category, errors, time and tool calls per question.
For each (MedRAX, alone) pair with the same model: a per-question cross-table and, for questions
MedRAX gets wrong but the model alone gets right, the tools called and the end of the trace.
Totals are checked against each run's summary.json.
"""

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def load_run(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    preds = {r["question_id"]: r for r in load_jsonl(run_dir / "predictions.jsonl")}
    runs = {r.get("question_id"): r for r in load_jsonl(run_dir / "agent_runs.jsonl")}
    kind = "alone" if "baseline" in cfg else "medrax"
    summary_path = run_dir / "summary.json"
    return {
        "dir": run_dir, "label": cfg["label"], "kind": kind,
        "model": cfg["config"]["medrax"]["model"], "preds": preds, "runs": runs,
        "summary": json.loads(summary_path.read_text()) if summary_path.exists() else None,
    }


def categories(pred: dict) -> list:
    return pred.get("input", {}).get("question_data", {}).get("metadata", {}).get("categories", [])


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"


def run_table(runs: list) -> list:
    lines = ["| Run | Model | Accuracy | Errors | No answer | Median s/q | Mean tool calls |",
             "|---|---|---|---|---|---|---|"]
    for r in runs:
        p = list(r["preds"].values())
        correct = sum(x["is_correct"] for x in p)
        errors = sum(bool(x.get("error")) for x in p)
        no_answer = sum(not x.get("model_answer") for x in p)
        dur = st.median(x["duration"] for x in p) if p else 0
        tools = st.mean(x.get("num_tool_calls", 0) for x in p) if p else 0
        lines.append(f"| {r['kind']} | {r['model']} | {pct(correct, len(p))} | {errors} | "
                     f"{no_answer} | {dur:.1f} | {tools:.1f} |")
        s = r["summary"]
        if s and (s["correct"], s["total"]) != (correct, len(p)):
            lines.append(f"| ⚠ summary.json mismatch for {r['label']}: {s['correct']}/{s['total']} | | | | | | |")
    return lines


def category_table(runs: list) -> list:
    cats = sorted({c for r in runs for p in r["preds"].values() for c in categories(p)})
    lines = ["| Category | " + " | ".join(f"{r['kind']} {r['model']}" for r in runs) + " |",
             "|---|" + "---|" * len(runs)]
    for c in cats:
        row = []
        for r in runs:
            sel = [p for p in r["preds"].values() if c in categories(p)]
            row.append(pct(sum(p["is_correct"] for p in sel), len(sel)))
        lines.append(f"| {c} | " + " | ".join(row) + " |")
    return lines


def pair_section(medrax: dict, alone: dict, max_cases: int) -> list:
    common = sorted(set(medrax["preds"]) & set(alone["preds"]))
    grid = Counter()
    losses = []
    for q in common:
        m, a = medrax["preds"][q]["is_correct"], alone["preds"][q]["is_correct"]
        grid[(m, a)] += 1
        if a and not m:
            losses.append(q)
    lines = [f"### {medrax['model']}: MedRAX vs alone on {len(common)} shared questions", "",
             "| | alone right | alone wrong |", "|---|---|---|",
             f"| **MedRAX right** | {grid[(True, True)]} | {grid[(True, False)]} |",
             f"| **MedRAX wrong** | {grid[(False, True)]} | {grid[(False, False)]} |", ""]

    tool_counts = Counter(t for q in losses for t in medrax["runs"].get(q, {}).get("tools_used", []))
    all_tools = Counter(t for q in common for t in medrax["runs"].get(q, {}).get("tools_used", []))
    lines.append(f"Tools used in the {len(losses)} questions MedRAX loses (vs all {len(common)}): "
                 + ", ".join(f"{t} {tool_counts[t]}/{all_tools[t]}" for t in sorted(all_tools)))
    lines.append("")
    for q in losses[:max_cases]:
        p, run = medrax["preds"][q], medrax["runs"].get(q, {})
        lines += [f"<details><summary>{q}: MedRAX {p['model_answer'] or '∅'}, alone "
                  f"{alone['preds'][q]['model_answer']}, gold {p['correct_answer']}; tools "
                  f"{run.get('tools_used')}</summary>", "", "```",
                  (run.get("trace") or "")[-3000:], "```", "</details>", ""]
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-cases", type=int, default=15)
    args = ap.parse_args()

    runs = [load_run(Path(d)) for d in args.runs if (Path(d) / "config.json").exists()]
    runs = [r for r in runs if r["preds"]]
    runs.sort(key=lambda r: (r["model"], r["kind"]))

    lines = ["# Pilot report", "", "## Runs", ""] + run_table(runs)
    lines += ["", "## Per category", ""] + category_table(runs) + ["", "## MedRAX vs alone", ""]
    by_model = defaultdict(dict)
    for r in runs:
        by_model[r["model"]][r["kind"]] = r
    for model, pair in by_model.items():
        if {"medrax", "alone"} <= pair.keys():
            lines += pair_section(pair["medrax"], pair["alone"], args.max_cases)

    usage = []
    for r in runs:
        if r["kind"] == "alone":
            for run in r["runs"].values():
                for u in run.get("usage") or []:
                    if isinstance(u, dict):
                        usage.append((r["model"], u.get("input_tokens", 0), u.get("output_tokens", 0)))
    if usage:
        lines += ["", "## Token use (LLM-alone, per call)", ""]
        for model in sorted({u[0] for u in usage}):
            sel = [u for u in usage if u[0] == model]
            lines.append(f"- {model}: mean input {st.mean(u[1] for u in sel):.0f}, "
                         f"mean output {st.mean(u[2] for u in sel):.0f} tokens over {len(sel)} calls")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    print(text if not args.out else "\n".join(lines[:40]))


if __name__ == "__main__":
    main()
