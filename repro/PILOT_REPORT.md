# Pilot report

## Runs

| Run | Model | Accuracy | Errors | No answer | Median s/q | Mean tool calls |
|---|---|---|---|---|---|---|
| alone | gemini-3.5-flash | 63.9% (62/97) | 0 | 0 | 5.8 | 0.0 |
| medrax | gemini-3.5-flash | 67.0% (65/97) | 1 | 1 | 44.2 | 4.2 |
| alone | gemini-3.5-flash-lite | 72.2% (70/97) | 0 | 0 | 1.5 | 0.0 |
| medrax | gemini-3.5-flash-lite | 62.9% (61/97) | 0 | 0 | 10.3 | 2.9 |

## Per category

| Category | alone gemini-3.5-flash | medrax gemini-3.5-flash | alone gemini-3.5-flash-lite | medrax gemini-3.5-flash-lite |
|---|---|---|---|---|
| characterization | 76.9% (30/39) | 71.8% (28/39) | 76.9% (30/39) | 66.7% (26/39) |
| classification | 68.9% (42/61) | 73.8% (45/61) | 75.4% (46/61) | 63.9% (39/61) |
| comparison | 55.3% (21/38) | 60.5% (23/38) | 68.4% (26/38) | 65.8% (25/38) |
| detection | 56.8% (21/37) | 64.9% (24/37) | 64.9% (24/37) | 51.4% (19/37) |
| diagnosis | 75.6% (31/41) | 75.6% (31/41) | 78.0% (32/41) | 70.7% (29/41) |
| localization | 55.6% (20/36) | 55.6% (20/36) | 66.7% (24/36) | 61.1% (22/36) |
| reasoning | 63.9% (62/97) | 67.0% (65/97) | 72.2% (70/97) | 62.9% (61/97) |
| relationship | 53.8% (21/39) | 61.5% (24/39) | 71.8% (28/39) | 59.0% (23/39) |

## MedRAX vs alone

### gemini-3.5-flash: MedRAX vs alone on 97 shared questions

| | alone right | alone wrong |
|---|---|---|
| **MedRAX right** | 58 | 7 |
| **MedRAX wrong** | 4 | 28 |

Tools used in the 4 questions MedRAX loses (vs all 97): chest_xray_classifier 2/19, chest_xray_expert 8/223, chest_xray_report_generator 3/43, chest_xray_segmentation 0/4, llava_med_qa 5/120, xray_phrase_grounding 0/2

### gemini-3.5-flash-lite: MedRAX vs alone on 97 shared questions

| | alone right | alone wrong |
|---|---|---|
| **MedRAX right** | 56 | 5 |
| **MedRAX wrong** | 14 | 22 |

Tools used in the 14 questions MedRAX loses (vs all 97): chest_xray_classifier 15/77, chest_xray_expert 17/117, chest_xray_report_generator 11/70, chest_xray_segmentation 0/5, llava_med_qa 1/13, xray_phrase_grounding 0/2


## Token use (LLM-alone, per call)

- gemini-3.5-flash: mean input 2167, mean output 1126 tokens over 98 calls
- gemini-3.5-flash-lite: mean input 2204, mean output 57 tokens over 100 calls
