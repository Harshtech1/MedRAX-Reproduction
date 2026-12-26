# MedRAX reproduction log

Fresh reproduction of *MedRAX: Medical Reasoning Agent for Chest X-ray* (Fallahpour et al.,
ICML 2025, PMLR 267:15661–15676; arXiv 2502.02673) from the authors' official code.

- **Upstream:** `bowang-lab/MedRAX`, starting commit `d243cc5` (main, 2026-11-04).
- **Hardware:** NVIDIA DGX Spark: GB10 GPU (compute capability 12.1), aarch64, CUDA 13.0,
  about 120 GiB of unified memory. The paper used a single NVIDIA RTX 6000.
- **Rule:** every change from the official setup is listed below with its reason and
  evidence. Results are reported only from runs logged in `repro/evidence/`.

## Environment

| Item | Value |
|---|---|
| Python | 3.11 (uv venv at `.venv`) |
| PyTorch | 2.14.1+cu130 (official aarch64 CUDA 13.0 wheel from download.pytorch.org) |
| transformers | `4.46.0.dev0` at commit `88d9609`, as pinned upstream |
| bitsandbytes | 0.51.0; int8 and nf4 layers verified on GB10 |
| numpy | 1.26.4 (upstream requires `<2`) |

Recreate it:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch==2.14.1+cu130 torchvision==0.29.1+cu130 \
    --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[dev]" \
    -c <(printf 'torch==2.14.1+cu130\ntorchvision==0.29.1+cu130\n') \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

## Changes from the official setup

| # | Change | Why | Effect on results |
|---|---|---|---|
| P1 | `gdcm` → `python-gdcm>=3.0.10` in `pyproject.toml` | `gdcm` has no aarch64 wheels. `python-gdcm` ships the same `gdcm` module that pydicom uses. MedRAX code never imports it directly. | None. It only decodes compressed DICOM, and ChestAgentBench images are JPEG. |
| P2 | `diffusers>=0.20.0` → `diffusers==0.31.0` | The unpinned resolve picked 0.39.0, which imports `Dinov2WithRegistersConfig` from transformers. That class doesn't exist at the pinned transformers commit, so `medrax.tools` failed to import. 0.31.0 dates from the same period as that transformers version. | None. Only the RoentGen generation tool uses diffusers, and it isn't in the benchmark tool set. |
| P3 | `pyarrow>=10.0.0` → `pyarrow==18.1.0` | The unpinned resolve picked 27.0.0, which requires NumPy ≥ 2. Upstream requires `numpy<2`, and CheXagent's remote code imports pyarrow, so CheXagent failed to load. | None (import compatibility only). |
| P4 | CheXagent image prefill: `_enable_chexagent_image_prefill` in `medrax/tools/xray_vqa.py` | **CheXagent never saw its images.** Its remote code encodes images only when `past_key_values is None`, but `generate()` at the pinned transformers passes an empty `DynamicCache` on the first step. Measured: **0** calls to `visual.encode` per query, and the same answer ("No significant findings.") for four clearly abnormal X-rays. The fix passes `None` while the cache is still empty, which is the state the remote code was written for; later decoding steps are unchanged. After the fix: exactly 1 encode call per query and image-specific answers. Evidence: `repro/check_chexagent_prefill.py` → `repro/evidence/chexagent_image_prefill.json`. | **Large.** CheXagent is both a MedRAX tool and a paper baseline. Without P4 it answers from text alone. The authors' `experiments/benchmark_chexagent.py` calls `generate()` the same way and needs the same fix before the CheXagent baseline is run. |

| P5 | Controller LLM factory `medrax/llm.py`; `run.py` builds the LLM through it | Gemini controller substitution (see below). Provider is explicit (`medrax.provider`); a missing key is an error, never a silent switch of provider. Default stays `openai` (upstream behaviour). | Changes the controller only when a config selects Gemini. |
| P6 | `generator.py` reads answers with `message_text()` instead of raw `.content` | Gemini returns message content as a list of blocks (text plus thought signatures), not a string. `parse_final_json(msg.content)` would have failed on every Gemini answer and graded all of them wrong. | None for OpenAI. Required for Gemini. |
| P7 | LLM-alone baseline `repro/llm_baseline.py` takes the letter from the answer's last line first | Uses the authors' GPT-4o baseline prompt verbatim and their `evaluate()`. GPT-4o answered with a bare letter, but Gemini reasons first and puts the letter on its last line, which `extract_letter` misses (a smoke-test answer "C" was graded as no answer). Falls back to `extract_letter`. | Baseline grading only. The MedRAX run's answers come from the agent's `{"final_answer": ...}` JSON. |

| P8 | `MPLBACKEND=Agg` forced in `run.py`, `llm_baseline.py`, `slake_eval.py` (when unset or empty) | The runner calls tools from worker threads. The default matplotlib backend on this machine is `tkagg`, which is main-thread-only, so segmentation/grounding drawing aborted the MedRAX pilot at 27/97 (`Tcl_AsyncDelete: async handler deleted by the wrong thread`). Recorded answers were unaffected and the run resumed from `predictions.jsonl`. | None on answers (drawing backend only). |

### Run configuration (no code change)

- `HF_HUB_CACHE=~/models/medrax` and `HF_HUB_OFFLINE=1` for every run. CheXagent's remote code
  (XraySigLIP) and LLaVA-Med's vision tower (CLIP) load nested models without MedRAX's
  `cache_dir`. Making the default cache the same folder keeps every load on the recorded
  revisions, and offline mode stops a silent download of a different revision.
- `repro/download_models.py` downloads by commit SHA and writes `refs/main` → that SHA, so
  requests for `main` resolve to the recorded revision while offline.

## Benchmark data

`wanglab/chest-agent-bench` at revision `921e60440927f9893228d843c0206b755744252a`.

| Check | Result |
|---|---|
| `metadata.jsonl` SHA-256 | `45e429e3a3b8e4dbfa064cbdaa3f2960bee90cad9e0f25501e38da67597bc2a8` |
| `figures.zip` SHA-256 | `8d5ac156c267046aadf54f20d961896c6e73d31ec59b8f635d1b208fa1444226` (zip integrity test passed) |
| Questions / unique IDs / cases | 2,500 / 2,500 / 609 |
| Distinct images referenced / missing | 1,346 / 0 |

Category counts (multi-label): classification 1,517, comparison 1,026, diagnosis 1,024,
relationship 997, localization 983, characterization 981, detection 972; all 2,500 carry
`reasoning`.

## Tool verification

Each tool is built with the official factory `main.build_tools` (paper settings) and run on
`figures/11583/figure_1.jpg`; see `repro/smoke_tools.py`. Records: `repro/evidence/tools/`.

| Tool | Model | Status | Notes |
|---|---|---|---|
| ChestXRayClassifierTool | TorchXRayVision DenseNet-121 `densenet121-res224-all` | OK | 18 pathology outputs, as in the paper. Weights SHA-256 `56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899`. |
| ChestXRaySegmentationTool | PSPNet trained on ChestX-Det (TorchXRayVision) | OK | Weights SHA-256 `019b167eac6b729fc1bb92bbbc185fc1730aaa65819f4e3fe718186cadc044fc`. First run took 67 s on a shared GPU; to be re-timed. |
| ChestXRayReportGeneratorTool | SwinV2/BERT CheXpert-Plus findings + impression | OK | Report mentions diffuse bilateral pulmonary nodules, consistent with the case. |
| XRayVQATool | CheXagent-2-3b | OK after P4 | Before P4 the model was blind to images (see P4). About 12 GiB peak. Load takes about 3 min (remote code + bf16 cast). |
| XRayPhraseGroundingTool | MAIRA-2 (8-bit) | OK | Returns a bounding box. About 7.7 GiB peak. |
| LlavaMedTool | LLaVA-Med v1.5 Mistral-7B (8-bit) | OK | Runs, but answered "no nodules" for a nodule case. That's the model's quality (paper: 28.7% on ChestAgentBench), not a setup failure. About 8.2 GiB peak. |

All six tools together peak at about 29 GiB of GPU memory, measured one tool at a time.

### Model revisions

Downloaded by `repro/download_models.py`; record in `repro/evidence/model_revisions.json`.

| Repository | Revision | Matches earlier provenance record? |
|---|---|---|
| IAMJB/chexpert-mimic-cxr-findings-baseline | `5bed2b55` | yes |
| IAMJB/chexpert-mimic-cxr-impression-baseline | `dd9e8a79` | yes |
| StanfordAIMI/CheXagent-2-3b | `8f19b53a` | yes |
| StanfordAIMI/XraySigLIP__vit-l-16-siglip-384__webli | `f0edbf5d` | no (earlier pin `e80904a6`). The only commits since are two README edits, `config.json` and `preprocessor_config.json` are identical, and the CheXagent checkpoint supplies its own 408 vision tensors. No effect. |
| openai/clip-vit-large-patch14-336 | `ce19dc91` | yes |
| microsoft/llava-med-v1.5-mistral-7b | `91bb16c1` | yes |
| microsoft/maira-2 | `795a2b1c` | yes |

## Open questions

- **Were the paper's CheXagent numbers affected by the P4 bug?** The transformers pin
  (`88d9609`) has been in `pyproject.toml` since the initial public commit (2025-02-06), and at
  that pin CheXagent never encodes its images. Whether the paper's runs used this environment
  is unknown, so this is a question for the authors, not a claim. It matters for the CheXagent
  baseline (39.5%) and for CheXagent's contribution inside MedRAX. Answers in ChestAgentBench are
  skewed (B 43%, C 30%), so a model that never sees the image can still score well above the
  16.7% chance level.

- **Controller LLM: Gemini (decided 2026-12-24).** A documented *controller substitution* for
  the paper's GPT-4o. Results test the paper's claim (MedRAX with tools beats the same LLM alone)
  on the same model, data and grading. They are not the paper's absolute numbers, which the
  authors themselves say are no longer comparable because `gpt-4o` has changed.

## Controller: Gemini on Vertex AI

- **Access:** the key is a Vertex AI express-mode key (`AQ.` prefix). It's refused by
  `generativelanguage.googleapis.com` and works on `aiplatform.googleapis.com`
  (`medrax.vertexai: true`). Models available to the project: `gemini-3.5-flash-lite`,
  `gemini-3.5-flash`. Billing is on (paid tier).
- **Settings:** temperature 0.2 and top-p 0.95 (paper), 8 retries on transient errors.
  Config: `experiments/ace_medrax/configs/gemini.json`.
- **Splits:** `splits/chestagentbench_full.json` (all 609 cases, 2,500 questions) and
  `splits/chestagentbench_pilot25_seed42.json` (25 random cases, 97 questions).

### Smoke tests

| Run | Questions | Result | Notes |
|---|---|---|---|
| Gemini-alone, flash-lite | 3 | 2/3 | Exposed the last-line letter issue (P7). Rerun pending. |
| MedRAX + Gemini flash-lite, all six tools | 2 | 2/2 | Real tool calls (CheXagent, classifier), JSON answers parsed, no follow-up needed, 9–13 s per question. |

Commands:

```bash
export HF_HUB_CACHE=~/models/medrax HF_HUB_OFFLINE=1 MEDRAX_MODEL_DIR=~/models/medrax
# MedRAX
.venv/bin/python -m experiments.ace_medrax.run --mode eval \
    --config experiments/ace_medrax/configs/gemini.json --label medrax-gemini
# Gemini alone
.venv/bin/python repro/llm_baseline.py \
    --config experiments/ace_medrax/configs/gemini.json --label gemini-alone
# add --set split_file=experiments/ace_medrax/splits/chestagentbench_pilot25_seed42.json for the pilot
```

## Tables 2 and 4: datasets

Provenance: `repro/evidence/datasets_slake_chexbench.json`.

- **Table 4 (SLAKE):** `BoKelvin/SLAKE` (CC-BY-4.0) in `~/data/slake`. The paper's filter (English,
  X-ray, close-ended) gives exactly **114 questions on 30 images**, matching the paper. Evaluator:
  `repro/slake_eval.py` (exact-match accuracy and ground-truth-word recall). In the paper only
  MedRAX was run; its baseline rows are copied from M4CXR. We run MedRAX and add Gemini-alone as a
  control. Smoke test (Gemini-alone, flash, 5 questions): 5/5.
- **Table 2 (CheXbench):** `StanfordAIMI/chexbench` is gated. This account gets 403; access needs a
  request with CITI training and data-use agreements. **Blocked until access is granted.**

## Local baselines (Table 1: CheXagent, LLaVA-Med)

`repro/local_baseline.py` reproduces the authors' baseline scripts, in-process, through the shared
`evaluate()`:
- **CheXagent:** verbatim system and question prompts, all images, greedy decoding with
  max_new_tokens 512, the authors' `validate_answer`. Loaded via `XRayVQATool`, so P4 applies. The
  official `experiments/benchmark_chexagent.py` lacks P4, so there CheXagent never sees the images.
- **LLaVA-Med:** the authors served it with a controller/worker; here it runs in-process with the
  same weights (8-bit). Everything else follows their request: the `mistral_instruct` template,
  the prompt followed by `<image>` (their `system_prompt` is never added to the conversation), the
  first image only, padded to 640×640, sampling with temperature 0.5, top_p 1.0 and
  max_new_tokens 150, up to 3 attempts, and the authors' `validate_answer`. Seeded per question.
- **Llama-3.2-90B** (`repro/llama_baseline.py`): Meta's repo is gated, so an open 4-bit (nf4) copy,
  `unsloth/Llama-3.2-90B-Vision-Instruct-bnb-4bit` at `8a264efb`, is used. Deviations: the authors called the
  model through OpenRouter; the system text is placed in the user message (the chat template rejects
  a system message with images); up to 3 attempts; seeded per question. Authors' order (text, then
  images): 1,439/2,499, no errors, every answer a clear letter.
  Images first (`--images-first`): 1,493/2,499, no errors.

Smoke tests (3 pilot questions): both run and parse, with CheXagent 0/3 and LLaVA-Med 2/3.

## Decision: segmentation visualization (planned P9) not applied

Segmentation spends about 99% of a call in its 300-dpi `savefig`, but in the 97-question pilot the
agent called segmentation only 5 times. Across 2,500 questions the saving would be about 20
minutes, which doesn't justify changing the authors' tool code. Not applied.

## Pilot results (97 questions, 25 cases) and model choice

Full report: `repro/PILOT_REPORT.md`.

| Model | Gemini-alone | MedRAX | MedRAX − alone | MedRAX wins / losses |
|---|---|---|---|---|
| gemini-3.5-flash | 63.9% | 67.0% | +3.1 | 7 / 4 |
| gemini-3.5-flash-lite | 72.2% | 62.9% | −9.3 | 5 / 14 |
| paper (GPT-4o) | 56.4% | 63.1% | +6.7 | n/a |

- **flash-lite:** in 7 of its 14 losses, the agent asked CheXagent to choose an option and
  adopted CheXagent's wrong letter. No setup errors.
- **flash:** one question hit the authors' 30-step limit (`GraphRecursionError`) and is graded
  wrong, per the paper's rule.
- **Choice: gemini-3.5-flash** for the full run. It reproduces the direction of the paper's claim
  and is closer to GPT-4o's class. 97 questions can't establish either gap; the full run decides.
- **Full-run setting:** `ace.test_workers=4`, the authors' default. Tool calls stay serialized
  behind the runner's lock, so only LLM calls overlap. The pilot used 2 workers.
- **Logging addition:** `generator.py` now records per-question LLM calls and token counts
  (`usage` in `agent_runs.jsonl`). Logging only, guarded so it can't produce an error.

## Full runs, 24–26 December 2026 (2,499 questions; one has no image)

Results and discussion: `REPORT.md`. Operational record:

- **MedRAX + gemini-3.5-flash:** 1,877/2,499. Started 24 Dec 23:32 with 4 workers. Killed at 02:50 on
  25 Dec by a system out-of-memory event while another training job shared the GPU; resumed 13:42.
  Stopped 26 Dec 00:12 on Vertex 429 errors; the last 107 questions ran with 2 workers (so the run's
  `config.json` shows 2). Only records that failed on API errors (429/504) were removed and asked
  again. The 24 `GraphRecursionError` records are kept and graded wrong.
- **Gemini alone:** 1,877/2,499, one uninterrupted run.
- **CheXagent with P4:** 907/2,499. **Without P4** (`repro/chexagent_without_p4.py`): 787/2,499.
- **LLaVA-Med as released:** 267/2,499; 3.1% of questions have a clear letter
  (`repro/grade_letters.py`). The authors' `system_prompt` is never sent, and their fallback parser
  reads the article "a" as option A.
- **LLaVA-Med with that instruction sent** (`repro/llavamed_with_instruction.py`): deviation from the
  authors' script, run separately. 533/2,499; 45.5% clear letters; 403/2,499 counting only clear letters.
- `repro/overnight_pipeline.py` is the unattended queue used for these runs.
- **SLAKE** (`repro/run_slake.sh`, 26 Dec 21:50 to 22:06): MedRAX 106/114, one `GraphRecursionError` kept as wrong;
  Gemini alone 97/114. No API failures, one pass each.
