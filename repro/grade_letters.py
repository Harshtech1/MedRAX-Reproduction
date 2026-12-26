"""Share of replies that state a clear option letter (unlike the authors' parser, the English word "a" does not count)."""
import json, re, sys
PATS = [r"^\s*\(?([A-F])\)?\s*[\.\):]?\s*$",
        r"(?:[Aa]nswer|[Oo]ption|LETTER)[^A-Za-z]*(?:is|IS)?[^A-Za-z]*([A-F])\b(?!\s+[a-z])",
        r"(?:^|\s)\(?([A-F])\)", r"^\s*([A-F])[\.:]"]


def strict(text):
    for p in PATS:
        m = re.search(p, text or "")
        if m:
            return m.group(1)
    return None


def grade(run):
    load = lambda n: {r["question_id"]: r for r in map(json.loads, open(f"{run}/{n}"))}
    pred, runs = load("predictions.jsonl"), load("agent_runs.jsonl")
    got = {q: next((g for g in (strict(a["text"]) for a in runs[q]["attempts"]) if g), None) for q in pred}
    n = len(pred)
    return {"n": n, "clear_letter": sum(bool(g) for g in got.values()) / n,
            "strict_accuracy": sum(got[q] == pred[q]["correct_answer"] for q in pred) / n,
            "authors_accuracy": sum(p["is_correct"] for p in pred.values()) / n}


if __name__ == "__main__":
    print(json.dumps(grade(sys.argv[1]), indent=2))
