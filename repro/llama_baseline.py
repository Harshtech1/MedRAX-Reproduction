"""Llama-3.2-90B-Vision baseline on ChestAgentBench (paper Table 1), run locally in 4-bit.

Follows experiments/benchmark_llama.py: system prompt, question prompt and `validate_answer` are
read from that file, all images of the question are sent after the text, temperature 0.2.
DEVIATIONS: the authors called the model through OpenRouter; here a 4-bit (nf4) copy runs on the
local GPU, up to 3 attempts are made when no letter is found, and sampling is seeded per question.
The model's chat template rejects a system message combined with images, so the system text is placed
at the start of the user message. The authors send text, then images; Llama-3.2-Vision lets only the
text AFTER an image attend to it, so --images-first tests the other order.
"""
import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "repro")]
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import local_baseline as lb  # noqa: E402

REPO = "unsloth/Llama-3.2-90B-Vision-Instruct-bnb-4bit"


def from_authors_script():
    tree = ast.parse((ROOT / "experiments/benchmark_llama.py").read_text())
    system = next(n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", "") == "system_prompt")
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_answer")
    ns = {"re": re, "Optional": Optional}
    exec(compile(ast.Module([func], []), "benchmark_llama.py", "exec"), ns)
    return system, ns["validate_answer"]


SYSTEM, VALIDATE = from_authors_script()


class LlamaAlone(lb._LocalGenerator):
    max_attempts = 3

    def __init__(self, run_log_path, images_first=False):
        super().__init__(REPO, run_log_path)
        self.images_first = images_first
        from transformers import AutoProcessor, MllamaForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(REPO)
        self.net = MllamaForConditionalGeneration.from_pretrained(REPO, device_map={"": 0}, torch_dtype=torch.bfloat16)
        self.net.eval()

    def answer_once(self, question: str, image_paths: List[str], seed: int) -> str:
        images = [Image.open(p).convert("RGB") for p in image_paths]
        text = [{"type": "text", "text": SYSTEM + "\n" + lb.QUESTION_PROMPT.format(question=question)}]
        pics = [{"type": "image"} for _ in images]
        messages = [{"role": "user", "content": pics + text if self.images_first else text + pics}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        batch = self.processor(images=images, text=prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.net.generate(**batch, do_sample=True, temperature=0.2, top_p=1.0, max_new_tokens=128)
        return self.processor.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def validate(self, text):
        return VALIDATE(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="llama-3.2-90b-4bit-alone")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--images-first", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    config = lb.load_config("experiments/ace_medrax/configs/gemini.json")
    rows, s = lb.load_metadata(config["data_dir"]), config["split"]
    splits = lb.load_or_create_splits(config["split_file"], rows, s["n_train_cases"], s["n_val_cases"], s["seed"])
    processor = lb.ChestAgentBenchProcessor(config["data_dir"], **config["data"])
    samples = processor.process_task_data(lb.rows_for_cases(rows, splits["test"]))[: args.max_samples]
    os.makedirs(args.out_dir, exist_ok=True)
    Path(args.out_dir, "config.json").write_text(json.dumps(
        {"args": vars(args), "model": REPO, "revision": json.load(open("repro/evidence/llama_revision.json"))["revision"],
         "temperature": 0.2, "top_p": 1.0, "max_new_tokens": 128, "script": "repro/llama_baseline.py"}, indent=2))
    lb.evaluate(LlamaAlone(os.path.join(args.out_dir, "agent_runs.jsonl"), args.images_first), processor, samples,
                playbook="", out_dir=args.out_dir, run_label=args.label, workers=1)


if __name__ == "__main__":
    main()
