"""LLaVA-Med baseline with the authors' letter-only instruction actually sent to the model.

DEVIATION from experiments/benchmark_llavamed.py: that script defines `system_prompt` but never
adds it to the conversation. Here the same text is placed before the question. Everything else
(data, image handling, sampling, seeds, grading) is local_baseline.py --model llavamed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro")]
import local_baseline  # noqa: E402

# Verbatim from experiments/benchmark_llavamed.py::create_inference_request
SYSTEM = ("You are a medical imaging expert. Your answer MUST be a SINGLE LETTER (A/B/C/D/E/F), "
          "provided in this format: 'The SINGLE LETTER answer is: X'.\n")
local_baseline.QUESTION_PROMPT = SYSTEM + local_baseline.QUESTION_PROMPT

if __name__ == "__main__":
    local_baseline.main()
