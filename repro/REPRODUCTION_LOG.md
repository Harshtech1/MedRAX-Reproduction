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
| ChestXRayReportGeneratorTool | SwinV2/BERT CheXpert-Plus findings + impression | pending | |
| XRayVQATool | CheXagent-2-3b | pending | |
| XRayPhraseGroundingTool | MAIRA-2 (8-bit) | pending | |
| LlavaMedTool | LLaVA-Med v1.5 Mistral-7B (8-bit) | pending | |

Hugging Face revisions actually downloaded: `repro/evidence/model_revisions.json`.

## Open questions

- **Controller LLM.** The paper used GPT-4o (early 2025). The authors' README warns that the
  model behind `gpt-4o` has changed since, so the reproduction compares MedRAX with a GPT-4o-only
  baseline run on the same model at the same time, rather than chasing 63.1% exactly. Not yet chosen.
