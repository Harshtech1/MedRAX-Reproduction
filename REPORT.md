# Reproduction of MedRAX: results report

**Paper:** *MedRAX: Medical Reasoning Agent for Chest X-ray*, Fallahpour et al., ICML 2025 ([arXiv 2502.02673](https://arxiv.org/abs/2502.02673))
**Prepared by:** Harsh Vardhan
**Date:** 26 December 2026
**Status:** Table 1 complete; Table 4 (SLAKE) running

## 1. Summary

We rebuilt MedRAX from the authors' code and evaluated it on ChestAgentBench, the paper's main benchmark. The controller model is Gemini 3.5 Flash, used in place of the paper's GPT-4o.

- **The system is reproduced.** The agent and all six medical tools run, and the full benchmark was completed.
- **The paper's main claim is not reproduced with this controller.** The paper reports that MedRAX beats its own controller model used alone by 6.7 points (63.1% vs 56.4%). We find no difference: both answer **1,877 of 2,499** questions correctly (75.1%). The 95% confidence interval for the difference is −1.2 to +1.2 points, which excludes a gain of 6.7.
- **This does not show that the paper is wrong.** The controller is a different and stronger model. A GPT-4o run is needed to test the original claim directly.
- **We found two problems in the released code** that affect the CheXagent and LLaVA-Med baselines (Section 5).
- **The Llama-3.2-90B baseline matches the paper closely:** 57.6% against 57.9%.
- **Tables 2 and 3 have not been run** because they need restricted data. Table 4 is running.

## 2. What was reproduced

| Paper result | Status | Note |
|---|---|---|
| Table 1: controller model alone | Complete | Gemini 3.5 Flash instead of GPT-4o |
| Table 1: MedRAX | Complete | Gemini 3.5 Flash with the paper's six tools |
| Table 1: CheXagent | Complete | With a fix for a code problem (Section 5.1) |
| Table 1: LLaVA-Med | Complete | As released and with a correction (Section 5.2) |
| Table 1: Llama-3.2-90B | Complete | Compressed (4-bit) copy, run locally |
| Table 2: CheXbench | Not run | Access request and CITI certificate needed |
| Table 3: MIMIC-CXR reports | Not run | PhysioNet access needed |
| Table 4: SLAKE | Running | 114 questions |

## 3. Setup

| Item | Paper | This work |
|---|---|---|
| Controller | GPT-4o | Gemini 3.5 Flash (Vertex AI) |
| Sampling | temperature 0.2, top-p 0.95 (authors' code) | Same |
| Tools | Six | Same six: classifier, segmentation, report generator, CheXagent, MAIRA-2, LLaVA-Med |
| Step limit | 30 (authors' code) | Same; questions that reach it count as wrong |
| Benchmark | ChestAgentBench, 2,500 questions | 2,499 questions from 609 cases; one question has no image and is skipped |
| Hardware | NVIDIA RTX 6000 | NVIDIA DGX Spark (GB10, ARM64) |

Every question has six options, so random guessing scores 16.7%. The correct answers are unevenly distributed: always answering "B" would score **43.2%**.

## 4. Main results (Table 1)

### 4.1 Overall accuracy

| Model | This work | Paper |
|---|---|---|
| **MedRAX** | **75.1%** (Gemini 3.5 Flash) | 63.1% (GPT-4o) |
| **Controller alone** | **75.1%** (Gemini 3.5 Flash) | 56.4% (GPT-4o) |
| Llama-3.2-90B (4-bit copy) | 57.6% | 57.9% |
| CheXagent | 36.3% | 39.5% |
| LLaVA-Med, authors' script as released | 10.7%, not meaningful (Section 5.2) | 28.7% |
| LLaVA-Med, instruction added | 21.3% | 28.7% |

### 4.2 MedRAX against its controller alone

Both systems answered the same 2,499 questions.

| Measure | Value |
|---|---|
| Correct, MedRAX / Gemini alone | 1,877 / 1,877 |
| Only MedRAX correct | 126 |
| Only Gemini alone correct | 126 |
| Difference (95% CI, bootstrap over cases) | 0.0 points (−1.2 to +1.2) |
| Paper's difference with GPT-4o | +6.7 points |

MedRAX reached the 30-step limit on 24 questions, which count as wrong. Without those questions the scores are 75.8% and 75.6%, so the conclusion is the same.

### 4.3 Accuracy by category

Questions can belong to more than one category.

| Category | Questions | MedRAX | Gemini alone | Difference | Paper: MedRAX − GPT-4o |
|---|---|---|---|---|---|
| Detection | 972 | 76.9 | 74.5 | +2.4 | +5.4 |
| Classification | 1,517 | 76.3 | 75.9 | +0.4 | +8.3 |
| Localization | 982 | 73.3 | 73.8 | −0.5 | +4.6 |
| Comparison | 1,025 | 71.1 | 74.1 | −3.0 | +6.3 |
| Relationship | 996 | 72.2 | 74.0 | −1.8 | +4.1 |
| Diagnosis | 1,024 | 76.6 | 76.6 | 0.0 | +9.9 |
| Characterization | 981 | 79.0 | 76.4 | +2.6 | +7.9 |

The tools appear to help with detecting and characterizing findings, and to hurt with comparison and relationship questions. We did not test these category differences for significance, so they are observations, not conclusions.

### 4.4 How the agent used its tools

MedRAX made 10,614 tool calls, about 4.2 per question.

| Tool | Calls | Share |
|---|---|---|
| CheXagent | 5,587 | 53% |
| LLaVA-Med | 3,352 | 32% |
| Report generator | 1,170 | 11% |
| Classifier | 419 | 4% |
| Phrase grounding (MAIRA-2) | 75 | 0.7% |
| Segmentation | 11 | 0.1% |

**About 84% of the calls went to CheXagent and LLaVA-Med**, both of which score far below Gemini when used alone. This may explain why the tools gave no overall gain, but we have not tested that.

## 5. Problems found in the released code

### 5.1 CheXagent does not see the images

With the `transformers` version pinned by the authors, CheXagent's image encoder is never called, so the model answers from the text alone. We corrected this and measured the effect on the full benchmark.

| CheXagent | Accuracy |
|---|---|
| As released (images ignored) | 31.5% |
| With our fix | 36.3% |
| Paper | 39.5% |

The fix adds 4.8 points (95% CI +2.2 to +7.5). We do not know whether the paper's own runs were affected; this is a question for the authors. All MedRAX results in this report use the fix.

### 5.2 The LLaVA-Med script produces answers that cannot be graded

The authors' script defines an instruction to reply with a single letter but never sends it to the model. As a result, LLaVA-Med writes sentences, and only **3%** of its questions get a clear option letter. The grading code then often reads the English word "a" as answer A. The resulting 10.7% is therefore not a valid measure of the model.

Adding the unused instruction raises the share with a clear letter to **45%**. Accuracy is 21.3% with the authors' grading, or 16.1% if only clear letters count. Random guessing scores 16.7%. This baseline should be treated with caution in either version.

## 6. Limitations

1. **Different controller.** Absolute scores cannot be compared with the paper's GPT-4o scores.
2. **Controller chosen after a small pilot.** On 97 questions, 3.5 Flash favoured MedRAX (67.0% vs 63.9%) and 3.5 Flash-Lite favoured the model alone (72.2% vs 62.9%). We ran only 3.5 Flash in full. We therefore chose the model that looked better for MedRAX, and the full run still shows no gain.
3. **One run per system.** Sampling is not fully deterministic, and we have not measured variation between runs.
4. **Possible prior exposure.** The benchmark is built from public Eurorad cases, so a recent model may have seen some of them in training. We did not test for this.
5. **Interrupted run.** The MedRAX run stopped several times because of a memory crash and API limits. Questions that failed on API errors were asked again; valid answers were never repeated.
6. **Weak baselines.** CheXagent and LLaVA-Med score below the 43.2% obtained by always answering "B".

## 7. Cost

At list price, the recorded usage of the two full Gemini runs is about **$242**: $204 for MedRAX and $38 for Gemini alone. MedRAX costs about five times as much and takes far longer per question (median 47 s against 4 s) for the same accuracy.

## 8. Recommended next steps

| Step | Needed from the lab |
|---|---|
| **1. GPT-4o run of MedRAX and GPT-4o alone.** The most direct test of the paper's claim. The current GPT-4o may differ from the version in the paper. | OpenAI API budget |
| **2. SLAKE (Table 4).** Ready to start. | About $11 of Gemini budget |
| **3. CheXbench (Table 2).** | Dataset access |
| **4. MIMIC-CXR (Table 3).** | PhysioNet access |
| **5. Ask the authors** about the two code problems in Section 5. | Your approval to contact them |

For the novelty work, we suggest comparing any new method against **both** MedRAX and the controller alone, because MedRAX by itself is not a stronger baseline here.

## 9. Where to find the evidence

| Content | Location |
|---|---|
| All changes from the authors' code, with reasons | [repro/REPRODUCTION_LOG.md](repro/REPRODUCTION_LOG.md) |
| Pilot report | [repro/PILOT_REPORT.md](repro/PILOT_REPORT.md) |
| MedRAX answers and full agent traces | [repro/runs/20261224_233247_full-medrax-gemini-3.5-flash](repro/runs/20261224_233247_full-medrax-gemini-3.5-flash) |
| Gemini alone | [repro/runs/20261224_233247_full-alone-gemini-3.5-flash](repro/runs/20261224_233247_full-alone-gemini-3.5-flash) |
| Llama-3.2-90B | [repro/runs/20261226_full-llama-3.2-90b-4bit-text-first](repro/runs/20261226_full-llama-3.2-90b-4bit-text-first) |
| CheXagent, with fix | [repro/runs/20261226_002824_full-chexagent-alone](repro/runs/20261226_002824_full-chexagent-alone) |
| CheXagent, as released | [repro/runs/20261226_full-chexagent-without-p4](repro/runs/20261226_full-chexagent-without-p4) |
| LLaVA-Med, as released | [repro/runs/20261226_002824_full-llavamed-alone](repro/runs/20261226_002824_full-llavamed-alone) |
| LLaVA-Med, instruction added | [repro/runs/20261226_full-llavamed-with-instruction](repro/runs/20261226_full-llavamed-with-instruction) |
