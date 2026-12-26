"""Unattended queue. Strictly one GPU job at a time (two at once caused the 25 Dec memory crash).

1. Wait for medrax-local-baselines (CheXagent, then LLaVA-Med); resume it once if incomplete.
2. If Gemini Flash answers, finish the MedRAX questions that are missing or failed on API errors,
   with a hard spending cap. If Flash is unavailable, do step 3 first and then keep checking.
3. CheXagent without fix P4 (no API cost).

Step 2 costs money, so it is held until the file repro/ALLOW_PAID exists.

`--check` tests the helpers without starting anything.
"""
import json, os, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
PY = str(ROOT / ".venv/bin/python")
RUN = ROOT / "repro/runs/20261224_233247_full-medrax-gemini-3.5-flash"
BLIND = ROOT / "repro/runs/20261226_full-chexagent-without-p4"
CONFIG = "experiments/ace_medrax/configs/gemini.json"
TOTAL = 2499
ALLOW_PAID = ROOT / "repro/ALLOW_PAID"  # the paid MedRAX step runs only if this file exists
CAP_USD = 9.0                      # total across all attempts of this pipeline
PRICE_IN, PRICE_OUT = 1.50e-6, 9.00e-6  # gemini-3.5-flash list price per token
ENV = {**os.environ, "HF_HUB_CACHE": str(Path.home() / "models/medrax"), "HF_HUB_OFFLINE": "1",
       "MEDRAX_MODEL_DIR": str(Path.home() / "models/medrax"), "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def rows(path):
    out = []
    if Path(path).exists():
        for line in open(path):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # line still being written
                pass
    return out


def api_failed(r):
    return str(r.get("error") or "").startswith(("GoogleRateLimitError", "GoogleAPIError"))


def cost(recs):
    use = [r.get("usage") or {} for r in recs]
    return sum(u.get("input_tokens", 0) * PRICE_IN + u.get("output_tokens", 0) * PRICE_OUT for u in use)


def flash_ok(n=3):
    from dotenv import dotenv_values
    from google import genai
    client = genai.Client(vertexai=True, api_key=dotenv_values(".env")["GEMINI_API_KEY"])
    for _ in range(n):
        try:
            client.models.generate_content(model="gemini-3.5-flash", contents="Reply with the single word OK")
        except Exception as e:  # noqa: BLE001
            return False, str(e)[:60]
        time.sleep(2)
    return True, "OK"


def active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def valid_count():
    return sum(not api_failed(r) for r in rows(RUN / "predictions.jsonl"))


def finish_medrax(spent):
    """One attempt. Returns dollars spent. API-failed records are backed up, then retried."""
    backup = ROOT / f"repro/logs/backup_full-medrax_{datetime.now():%Y%m%d_%H%M%S}"
    shutil.copytree(RUN, backup)
    bad = {r["question_id"] for r in rows(RUN / "predictions.jsonl") if api_failed(r)}
    for name in ("predictions.jsonl", "agent_runs.jsonl"):
        keep = [l for l in open(RUN / name) if json.loads(l)["question_id"] not in bad]
        tmp = RUN / f"{name}.tmp"
        tmp.write_text("".join(keep))
        os.replace(tmp, RUN / name)
    start = len(rows(RUN / "agent_runs.jsonl"))
    log(f"MedRAX: {start} valid, {TOTAL - start} to run, cap left ${CAP_USD - spent:.2f}, backup {backup.name}")
    with open("repro/logs/full-medrax.log", "a") as out:
        p = subprocess.Popen([PY, "-m", "experiments.ace_medrax.run", "--mode", "eval", "--config", CONFIG,
                              "--set", 'medrax.model="gemini-3.5-flash"', "ace.test_workers=2",
                              "--label", "full-medrax-gemini-3.5-flash", "--out-dir", str(RUN)],
                             env=ENV, stdout=out, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(15)
            new = rows(RUN / "agent_runs.jsonl")[start:]
            reason = None
            if spent + cost(new) >= CAP_USD - 0.40:  # room for the two questions in flight
                reason = "spending cap reached"
            elif len(new) >= 4 and all(api_failed(r) for r in new[-4:]):
                reason = "Gemini is rejecting requests again"
            if reason:
                log(f"Stopping MedRAX: {reason}")
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    used = cost(rows(RUN / "agent_runs.jsonl")[start:])
    log(f"MedRAX attempt ended: valid {valid_count()}/{TOTAL}, this attempt about ${used:.2f}")
    return used


def blind():
    if len(rows(BLIND / "predictions.jsonl")) >= TOTAL:
        return
    log("CheXagent without P4: starting (no API cost)")
    with open("repro/logs/full-chexagent-without-p4.log", "a") as out:
        rc = subprocess.run([PY, "repro/chexagent_without_p4.py", "--model", "chexagent", "--config", CONFIG,
                             "--label", "full-chexagent-without-p4", "--out-dir", str(BLIND)],
                            env=ENV, stdout=out, stderr=subprocess.STDOUT).returncode
    log(f"CheXagent without P4: exit {rc}, {len(rows(BLIND / 'predictions.jsonl'))}/{TOTAL}")


def main():
    if "--check" in sys.argv:
        agent = rows(RUN / "agent_runs.jsonl")
        print("valid", valid_count(), "recorded cost $%.2f" % cost(agent),
              "per valid question $%.4f" % (cost(agent) / valid_count()), "flash", flash_ok(1),
              "baselines active", active("medrax-local-baselines"))
        return
    spent, attempts, told = 0.0, 0, False
    if "--medrax-first" in sys.argv and ALLOW_PAID.exists() and valid_count() < TOTAL:
        ok, why = flash_ok()
        if ok:
            attempts, spent = 1, finish_medrax(0.0)
        else:
            log(f"Flash unavailable: {why}")
    log("Waiting for CheXagent and LLaVA-Med")
    while active("medrax-local-baselines"):
        time.sleep(30)
    count = {m: max([len(rows(p)) for p in ROOT.glob(f"repro/runs/*_full-{m}-alone/predictions.jsonl")] or [0])
             for m in ("chexagent", "llavamed")}
    log(f"Baselines ended: {count}")
    if min(count.values()) < TOTAL:
        log("Baselines incomplete: resuming once")
        subprocess.run(["bash", "repro/run_local_baselines.sh"])
    deadline = time.time() + 24 * 3600
    while valid_count() < TOTAL and spent < CAP_USD - 0.5 and attempts < 6 and time.time() < deadline:
        if not ALLOW_PAID.exists():
            blind()
            if not told:
                log("Paid MedRAX step ON HOLD: waiting for the user's approval (repro/ALLOW_PAID)")
                told = True
            time.sleep(60)
            continue
        ok, why = flash_ok()
        if ok:
            attempts += 1
            spent += finish_medrax(spent)
        else:
            log(f"Flash unavailable: {why}")
            blind()
        if valid_count() < TOTAL:
            time.sleep(600)
    blind()
    log(f"QUEUE FINISHED: MedRAX valid {valid_count()}/{TOTAL}, about ${spent:.2f} spent")


if __name__ == "__main__":
    main()
