"""CheXagent-alone and LLaVA-Med-alone baselines on ChestAgentBench (paper Table 1).

Each baseline follows the authors' script and runs through the same `evaluate()`, data, split
and output format as the MedRAX and LLM-alone runs.

CheXagent (experiments/benchmark_chexagent.py):
    the authors' system prompt and question prompt verbatim; all images of the question; greedy
    decoding with max_new_tokens=512; the authors' `validate_answer`. The model is loaded
    through `XRayVQATool`, so fix P4 (image prefill) applies. The official script calls
    `generate()` the same way but without the fix, so there CheXagent would never see the images.

LLaVA-Med (experiments/benchmark_llavamed.py, served by the authors via a controller/worker):
    run in-process here with the same weights (8-bit, as the tool loads them). It follows the
    authors' request: the `mistral_instruct` template, the question prompt followed by `<image>`
    (their `system_prompt` is defined but never added to the conversation), the first image
    only, padded to 640x640 by their `process_image`, then sampling with temperature 0.5,
    top_p 1.0 and max_new_tokens 150, and the authors' `validate_answer`. Sampling is seeded
    per question for repeatability.

Usage (repository root):
    export HF_HUB_CACHE=~/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=~/models/medrax
    .venv/bin/python repro/local_baseline.py --model chexagent --config experiments/ace_medrax/configs/gemini.json \\
        --label chexagent-alone [--max-samples 3] [--out-dir <resume>]
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if not os.environ.get("MPLBACKEND"):
    os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from experiments.ace_medrax.data import (  # noqa: E402
    ChestAgentBenchProcessor, load_metadata, load_or_create_splits, rows_for_cases,
)
from experiments.ace_medrax.evaluate import evaluate  # noqa: E402
from experiments.ace_medrax.run import (  # noqa: E402
    DEFAULT_CONFIG, deep_update, load_config, parse_set_overrides, resolve_model_dir,
)

QUESTION_PROMPT = (
    "Given the following medical case:\n"
    "Please answer this multiple choice question:\n"
    "{question}\n"
    "Base your answer only on the provided images and case information."
)

# --- CheXagent: verbatim from experiments/benchmark_chexagent.py ------------------------------
CHEXAGENT_SYSTEM = """You are a medical imaging expert. Your task is to provide ONLY a single letter answer.
Rules:
1. Respond with exactly one uppercase letter (A/B/C/D/E/F)
2. Do not add periods, explanations, or any other text
3. Do not use markdown or formatting
4. Do not restate the question
5. Do not explain your reasoning

Examples of valid responses:
A
B
C

Examples of invalid responses:
"A."
"Answer: B"
"C) This shows..."
"The answer is D"
"""


def chexagent_validate_answer(response_text: str) -> Optional[str]:
    """Verbatim from experiments/benchmark_chexagent.py::validate_answer."""
    if not response_text:
        return None
    cleaned = response_text.strip().upper()
    if len(cleaned) == 1 and cleaned in "ABCDEF":
        return cleaned
    match = re.search(r"([A-F])", cleaned)
    return match.group(1) if match else None


# --- LLaVA-Med: verbatim from experiments/benchmark_llavamed.py ---------------------------------
LLAVAMED_PROMPT_SUFFIX = " Respond with your SINGLE LETTER answer: "


def llavamed_process_image(image_path: str, target_size: int = 640) -> Image.Image:
    """Verbatim from experiments/benchmark_llavamed.py::process_image."""
    image = Image.open(image_path)
    if image.mode != "RGB":
        image = image.convert("RGB")
    ratio = min(target_size / image.width, target_size / image.height)
    new_size = (int(image.width * ratio), int(image.height * ratio))
    image = image.resize(new_size, Image.LANCZOS)
    new_image = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    offset = ((target_size - new_size[0]) // 2, (target_size - new_size[1]) // 2)
    new_image.paste(image, offset)
    return new_image


def llavamed_validate_answer(response_text: str) -> Optional[str]:
    """Verbatim from experiments/benchmark_llavamed.py::validate_answer."""
    if not response_text:
        return None
    cleaned = response_text.strip()
    extraction_patterns = [
        r"(?:THE\s*)?(?:SINGLE\s*)?LETTER\s*(?:ANSWER\s*)?(?:IS:?)\s*([A-F])\b",
        r"(?:correct\s+)?(?:answer|option)\s*(?:is\s*)?([A-F])\b",
        r"\b(?:answer|option)\s*([A-F])[):]\s*",
        r"(?:most\s+likely\s+)?(?:answer|option)\s*(?:is\s*)?([A-F])\b",
        r"suggest[s]?\s+(?:that\s+)?(?:the\s+)?(?:answer\s+)?(?:is\s*)?([A-F])\b",
        r"characteriz[e]?d?\s+by\s+([A-F])\b",
        r"indicat[e]?s?\s+([A-F])\b",
        r"Option\s*([A-F])\b",
        r"\b([A-F])\)\s*",
        r"^\s*([A-F])\s*$",
    ]
    for pattern in extraction_patterns:
        matches = re.findall(pattern, cleaned, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                match = match[0] if match[0] in "ABCDEF" else None
            if match and match.upper() in "ABCDEF":
                return match.upper()
    context_matches = re.findall(r"\b([A-F])\b", cleaned.upper())
    context_letters = [m for m in context_matches if m in "ABCDEF"]
    if context_letters:
        return context_letters[0]
    return None


# --- generators (same interface as MedRAXGenerator / DirectLLMGenerator) ---------------------


class _LocalGenerator:
    max_attempts = 1

    def __init__(self, model_name: str, run_log_path: Optional[str]):
        self.model = model_name
        self.run_log_path = run_log_path

    def answer_once(self, question: str, image_paths: List[str], seed: int) -> str:
        raise NotImplementedError

    def validate(self, text: str) -> Optional[str]:
        raise NotImplementedError

    def generate(self, question: str, playbook: str, context: str = "",
                 reflection: str = "(empty)", call_id: str = "gen",
                 **_: Any) -> Tuple[str, List[str], Dict[str, Any]]:
        meta = json.loads(context) if context else {}
        image_paths = meta.get("image_paths", [])
        qid = str(meta.get("question_id", call_id))
        start, attempts, letter, error = time.time(), [], None, None
        for attempt in range(1, self.max_attempts + 1):
            seed = int(hashlib.sha256(f"{qid}:{attempt}".encode()).hexdigest()[:8], 16)
            try:
                text, error = self.answer_once(question, image_paths, seed), None
            except Exception as exc:  # noqa: BLE001
                text, error = "", f"{type(exc).__name__}: {exc}"
            letter = self.validate(text)
            attempts.append({"attempt": attempt, "text": text, "letter": letter, "error": error})
            if letter:
                break
        duration = time.time() - start
        if self.run_log_path:
            with open(self.run_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"call_id": call_id, "question_id": qid, "model": self.model,
                                    "timestamp": datetime.now().isoformat(),
                                    "duration": round(duration, 2), "attempts": attempts}) + "\n")
        response = "FINAL: " + json.dumps({"final_answer": letter or "", "bullet_ids": []})
        return response, [], {"role": "generator", "call_id": call_id, "model": self.model,
                              "total_time": duration, "num_tool_calls": 0,
                              "error": error if not letter else None}


class CheXagentAlone(_LocalGenerator):
    """Greedy decoding is deterministic, so one attempt (a retry would repeat the same output)."""

    max_attempts = 1

    def __init__(self, tool, run_log_path: Optional[str]):
        super().__init__("StanfordAIMI/CheXagent-2-3b", run_log_path)
        self.tool = tool  # XRayVQATool: model loaded with the P4 image-prefill fix

    def answer_once(self, question: str, image_paths: List[str], seed: int) -> str:
        tok, model = self.tool.tokenizer, self.tool.model
        query = tok.from_list_format([*[{"image": p} for p in image_paths],
                                      {"text": QUESTION_PROMPT.format(question=question)}])
        conv = [{"from": "system", "value": CHEXAGENT_SYSTEM}, {"from": "human", "value": query}]
        input_ids = tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(input_ids.to(self.tool.device), do_sample=False, num_beams=1,
                                    temperature=1.0, top_p=1.0, use_cache=True,
                                    max_new_tokens=512)[0]
        return tok.decode(output[input_ids.size(1): -1])

    def validate(self, text: str) -> Optional[str]:
        return chexagent_validate_answer(text)


class LlavaMedAlone(_LocalGenerator):
    """Sampling (temperature 0.5), so up to 3 attempts as in the paper's retry rule."""

    max_attempts = 3

    def __init__(self, tool, run_log_path: Optional[str]):
        super().__init__("microsoft/llava-med-v1.5-mistral-7b", run_log_path)
        self.tool = tool  # LlavaMedTool: tokenizer, model, image_processor (8-bit)

    def answer_once(self, question: str, image_paths: List[str], seed: int) -> str:
        from medrax.llava.constants import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                                            DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX)
        from medrax.llava.conversation import conv_templates
        from medrax.llava.mm_utils import process_images, tokenizer_image_token

        tool = self.tool
        text = QUESTION_PROMPT.format(question=question) + LLAVAMED_PROMPT_SUFFIX + "\n<image>"
        if tool.model.config.mm_use_im_start_end:  # as the LLaVA model worker does
            text = text.replace(DEFAULT_IMAGE_TOKEN,
                                DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
        conv = conv_templates["mistral_instruct"].copy()
        conv.append_message(conv.roles[0], text)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = llavamed_process_image(image_paths[0])  # the authors use the first image only
        image_tensor = process_images([image], tool.image_processor, tool.model.config)
        image_tensor = image_tensor.to(device=tool.model.device, dtype=tool.model.dtype)
        input_ids = tokenizer_image_token(prompt, tool.tokenizer, IMAGE_TOKEN_INDEX,
                                          return_tensors="pt").unsqueeze(0).to(tool.model.device)
        torch.manual_seed(seed)
        with torch.inference_mode():
            output_ids = tool.model.generate(input_ids, images=image_tensor, do_sample=True,
                                             temperature=0.5, top_p=1.0, max_new_tokens=150,
                                             use_cache=True)
        return tool.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

    def validate(self, text: str) -> Optional[str]:
        return llavamed_validate_answer(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["chexagent", "llavamed"], required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--label", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    os.chdir(ROOT)
    config = deep_update(load_config(args.config), parse_set_overrides(args.set))
    rows = load_metadata(config["data_dir"])
    s = config["split"]
    splits = load_or_create_splits(config["split_file"], rows, s["n_train_cases"],
                                   s["n_val_cases"], s["seed"])
    processor = ChestAgentBenchProcessor(config["data_dir"], **config["data"])
    samples = processor.process_task_data(rows_for_cases(rows, splits["test"]))[: args.max_samples]

    label = re.sub(r"[^A-Za-z0-9_.-]+", "-", args.label or f"{args.model}-alone")
    out_dir = args.out_dir or os.path.join(config["save_dir"], f"{datetime.now():%Y%m%d_%H%M%S}_{label}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "label": label, "config": config,
                   "baseline": {"local_model": args.model, "script": "repro/local_baseline.py"}},
                  f, indent=2)
    print(f"Output folder: {out_dir}")

    from main import build_tools

    model_dir = resolve_model_dir(config["medrax"])
    log = os.path.join(out_dir, "agent_runs.jsonl")
    if args.model == "chexagent":
        tool = build_tools(["XRayVQATool"], model_dir=model_dir)["XRayVQATool"]
        generator = CheXagentAlone(tool, log)
    else:
        tool = build_tools(["LlavaMedTool"], model_dir=model_dir)["LlavaMedTool"]
        generator = LlavaMedAlone(tool, log)

    # One GPU model, not thread-safe: run questions one at a time.
    evaluate(generator, processor, samples, playbook="", out_dir=out_dir, run_label=label, workers=1)


if __name__ == "__main__":
    main()
