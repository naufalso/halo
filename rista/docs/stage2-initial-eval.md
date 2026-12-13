# Stage 2 initial evaluation: hosted candidates on CTI benchmarks

Dates: Dec 4 and 5, 2026. Branch `stage2-base-model-eval`. The main results come from runs at git commit `5fd959f` and from earlier runs at `7571017`, all clean and unchanged during the run, with every stored prediction rescored at `630ea5c`. That rescore applies the PR #3 review fix to the MATH-500 fallback, which no longer reads an answer out of prose or a malformed reply; it turned one right Nemotron answer (worked in prose, then `{"answer": "75"}`) and two wrong replies into parse failures, and changed no other verdict. The actor-suite screen is rescored at `7571017`; later scorer changes do not touch its tasks.

## Summary

- The three training candidates were run on all 31 benchmarks, capped at 500 items per benchmark (10,811 of 27,569 items, one seed). Gemma 4 26B-A4B and Muse Glimmer 30B are tied on the 26 CTI tasks: our score averaged over tasks is 0.592 and 0.586, a paired difference of -0.005 ± 0.011. Nemotron 3.5 Lightning is behind at 0.494. On the 5 general-skill tasks, Gemma leads with 0.916, then Muse at 0.888 and Nemotron at 0.873.
- The two leaders are strong in different areas. Muse is ahead on weakness and attack-pattern mapping (AthenaBench RCM, CTIConnect ESD), on mitigations (AthenaBench RMS) and on AnnoCTR entity extraction. Gemma is ahead on detection rules (SigmaHQ T10 and T11), CyNER and MATH-500. Its CTIBench ATE lead (71.7% against 56.7%) is within item noise once Muse's 4 cut-off replies on that task are left out (see failure modes). Nemotron is below Gemma on almost every task, with the largest gaps on technique mapping, SigmaHQ and entity extraction.
- **A correction to the first version of this file:** it said low AthenaBench RMS scores were the task, not a format problem. That was wrong. The prompt's format example named a real mitigation, `M1042`, and the models copied it: in the earlier capped run it appeared in 43 to 68% of the 500 answers, against 12% of gold answers. With a placeholder example, the RMS F1 rose for Gemma (0.143 to 0.167) and Muse (0.172 to 0.211). RMS is still the lowest task after CTIConnect ESD.
- Before the full run, two pilots and an A/B test found and fixed seven prompt and scoring problems (below). All benchmark files that changed were rebuilt and published to the Hub (revisions `f967ab0` and `843ea38`).
- Gemma has fewer parse failures than Nemotron and costs less than Muse ($5.80 against $8.71 for the 10,811 items; Nemotron $3.98). It is also the only one of the three with an online GRPO path validated in Halo. Muse writes the shortest replies (626 completion tokens per item against 1,739 for Gemma and 2,231 for Nemotron).
- Spend on HF Inference for this stage so far: about $33.30 of the $300 credit ($18.15 for the pilots, the A/B test and the all-benchmark runs).

## Setup

All runs used the Hugging Face Inference router (`https://router.huggingface.co/v1`) with the provider pinned by a model suffix, through `python -m cybercti.eval` and `scripts/slurm/stage2_smoke_openrouter.sbatch` on `prod` CPU nodes.

| Model | Hub ID and provider | Sampling (from the model card) | Thinking |
|---|---|---|---|
| Gemma 4 26B-A4B | `google/gemma-4-26B-A4B-it:coreweave` | temperature 1.0, top_p 0.95, top_k 64 | `{"enabled": true}` |
| Muse Glimmer 30B | `meta-models/Muse-Glimmer-30B:deepinfra` | temperature 1.0, top_p 0.95, top_k 64 | effort `medium` |
| Nemotron 3.5 Lightning 30B-A3B | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:deepinfra` | temperature 1.0, top_p 0.95 | `{"enabled": true}` |
| Qwen3.6-35B-A3B (screen only) | `Qwen/Qwen3.6-35B-A3B:coreweave` | temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5 | `{"enabled": true}` |
| Qwen3.8-27B (screen only, comparison) | `Qwen/Qwen3.8-27B:reka` | temperature 1.0, top_p 0.95, top_k 20, min_p 0 | effort `medium` |
| gpt-oss-20b (screen only) | `openai/gpt-oss-20b:coreweave` | temperature 1.0, top_p 1.0 | effort `medium` |

- Seed 42, one run per model. The providers do not reproduce an output from a seed, so a seed labels the run rather than fixing it.
- `--max-tokens 16384`. The screen ran at 8,192 and then reran its truncated items at 16,384 (`scripts/slurm/stage2_retry_truncated.sbatch`); its numbers include those reruns. In the all-benchmark runs, replies cut at 16,384 tokens are kept as they are for every model.
- Scoring: ATE at the main-technique level and TAA name matching aligned with the source benchmarks; a JSON answer missing only its final brace is repaired; MATH-500 uses the MATH authors' answer equivalence and BFCL its own string standardization (docs/decisions.md).
- Each row records token usage, cost in USD as billed by the router, and the provider that served it. Every request was served by the pinned provider, with 0 API errors. In Gemma's all-benchmark run, CoreWeave ended 67 streams partway through the reasoning (`finish_reason` `error`, after 4,000 to 7,000 tokens). Those 67 rows were retried once with the same settings (job `1844652`) and all came back.

## Screen: actor suite, all hosted candidates

Actor suite (739 items: t18, CTIBench ATE and TAA, AthenaBench ATE and TAA), rescored at `7571017`. Correct counts per task; "Score" is our score averaged over items.

| Model | Correct /739 | Score | AthenaBench ATE /500 | AthenaBench TAA /100 | CTIBench ATE /60 | CTIBench TAA /50 | t18 score | Parse failures | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | 357 | 0.527 | 269 | 23 | 43 | 22 | 0.393 | 0 | $0.50 |
| Qwen3.6-35B-A3B | 348 | 0.516 | 275 | 16 | 40 | 17 | 0.339 | 4 | $2.03 |
| Muse Glimmer 30B | 338 | 0.507 | 251 | 29 | 38 | 20 | 0.358 | 5 | $0.90 |
| Qwen3.8-27B (comparison) | 336 | 0.497 | 271 | 12 | 40 | 13 | 0.295 | 6 | $1.14 |
| Nemotron 3.5 Lightning | 248 | 0.379 | 176 | 21 | 36 | 15 | 0.226 | 3 | $0.45 |
| gpt-oss-20b | 204 | 0.326 | 148 | 17 | 27 | 12 | 0.287 | 0 | $0.11 |

No model gets a t18 item fully correct, so t18 is compared on its partial-credit score.

## Pilots and fixes before the full run

Two pilots of 20 items per benchmark (the first 20 rows, then 20 random rows) and an A/B test on two prompts were run before the full run, about $2.40 in all. Every gold answer was scored against itself, and every verdict the new scorers changed was read. Each fix is recorded in docs/decisions.md.

| Problem found | Evidence | Fix |
|---|---|---|
| Format examples that name a real answer are copied | `M1042` in 43 to 68% of RMS answers in the earlier capped run (gold 12%); `CAPEC-66` in every Muse ESD answer in the first pilot | Placeholder examples (`Mxxxx`, `CAPEC-<num>`, `CWE-<num>`) |
| The MCQ letter and CVSS vector examples anchor answers | A/B on 500 items: predicted "A" fell from 124 to 98 (Gemma) and 112 to 88 (Nemotron), gold 74; Nemotron `AV:N/AC:L` fell from 397 to 317, gold 302 | `{"choice": "<LETTER>"}` and `CVSS:3.1/AV:_/AC:_/...` |
| CTIConnect questions ask "and why", so models add prose after the JSON | Nemotron 10 of 20 ATA and Muse 9 of 20 VCA parse failures | System prompts ask for the JSON object only |
| CTI-REALM gold is all main techniques, but the prompt allowed sub-techniques | Answers like `T1059.001` scored wrong against `T1059` | Prompt asks for the main technique; scored at that level |
| MATH answers in LaTeX were scored as wrong when equal | Unescaped `\frac` broke the JSON; `0.5` against `\frac{1}{2}` | The MATH authors' equivalence, and the answer read from the raw text |
| BFCL compared strings exactly | `x^2` against `x**2` | BFCL's own `standardize_string` |
| MATH answers given as a JSON number were rejected | Nemotron wrote 18 of 500 as `{"answer": 4}` | Read as text; affects 18 Nemotron verdicts, all wrong to right |

The first pilot's 38 verdicts changed by the new scorers were all wrong to right. After the fixes, the second pilot's remaining parse failures were all replies cut at the token limit, empty replies after reasoning, or one invalid JSON escape. Rebuilt benchmark files: AthenaBench RMS, CTI-REALM and the five CTIConnect sets, then CTIBench MCQ and VSP, AthenaBench CKT and VSP, CyberMetric-500, RedSage CTI and MMLU-Pro. Every other file rebuilt byte for byte, and the random picks of the capped subsets did not change.

## All benchmarks, capped at 500: the three training candidates

### Item selection and runs

`python -m cybercti.eval.subsets build --benchmark all --cap 500 --seed 42 --out-dir outputs/stage2/cap500_all` keeps at most 500 items per benchmark, ranked by `sha256("42:<task>:<id>")`. This is a uniform random sample that does not depend on file order. The picked ids and the checksums are in `configs/subsets/all_cap500_seed42.json`. Sampled: CTIBench MCQ, RCM and VSP, AthenaBench CKT, RCM and VSP, RedSage CTI, AnnoCTR, APTNER, CyNER and IFEval. Every other benchmark is kept whole.

Jobs `1844379` (Gemma, concurrency 64, 32 min), `1844380` (Muse, concurrency 16, 52 min) and `1844381` (Nemotron, concurrency 64, 39 min) ran 25 benchmarks (9,101 items) at `5fd959f`. The other six (CTIBench and AthenaBench RCM, ATE and TAA) did not change and come from the earlier capped run at `7571017` (jobs `1843572` to `1843574`). `outputs/stage2/baseline_check/merge_cap500_all.sh` joins the two with `subsets merge`, which checks that every subset item appears exactly once, then rescores at `ed70578`. Outputs: `outputs/stage2/final_cap500/<model>/rescored/`.

### Results per task

The paper-style metric is accuracy for multiple choice, ID mapping and attribution; mean absolute deviation of the CVSS base score for VSP (lower is better; an invalid vector counts as a deviation of 10); set F1 for RMS; entity F1 for the four NER sets and SigmaHQ T11; and our partial-credit score for t18. The best value per row is in bold.

| Task | Items | Gemma 4 26B-A4B | Muse Glimmer 30B | Nemotron 3.5 Lightning |
|---|---|---|---|---|
| *CTI knowledge* | | | | |
| CTIBench MCQ | 500 | **76.2%** | **76.2%** | 69.2% |
| AthenaBench CKT | 500 | 83.6% | **87.8%** | 80.8% |
| CyberMetric-500 | 500 | **96.4%** | 95.6% | 93.2% |
| RedSage CTI | 500 | **85.2%** | 84.8% | 81.0% |
| *Weakness and attack-pattern mapping* | | | | |
| CTIBench RCM | 500 | 66.6% | **67.6%** | 64.8% |
| AthenaBench RCM | 500 | 64.4% | **68.2%** | 63.4% |
| CTIConnect RCM | 290 | 55.5% | **58.3%** | 51.4% |
| CTIConnect VCA | 219 | 41.1% | **44.3%** | 27.9% |
| CTIConnect ESD (CAPEC) | 280 | 1.4% | **7.5%** | 1.4% |
| *Technique mapping* | | | | |
| CTIBench ATE | 60 | **71.7%** | 56.7% | 60.0% |
| AthenaBench ATE | 500 | **54.2%** | 50.8% | 35.2% |
| CTIConnect ATA | 160 | **48.1%** | 41.9% | 21.2% |
| CTIConnect ATD | 261 | 31.4% | **34.1%** | 19.2% |
| CTI-REALM | 50 | **56.0%** | 48.0% | 54.0% |
| AthenaBench RMS (mitigations, F1) | 500 | 0.167 | **0.211** | 0.085 |
| *Severity* | | | | |
| CTIBench VSP (MAD) | 500 | 0.98 | **0.89** | 1.77 |
| AthenaBench VSP (MAD) | 500 | 1.10 | **1.08** | 1.99 |
| *Attribution* | | | | |
| CTIBench TAA | 50 | **44.0%** | **44.0%** | 36.0% |
| AthenaBench TAA | 100 | 29.0% | **34.0%** | 20.0% |
| *Entity extraction (F1)* | | | | |
| AnnoCTR | 500 | 0.362 | **0.446** | 0.359 |
| APTNER | 500 | **0.620** | 0.616 | 0.485 |
| CyNER | 500 | **0.652** | 0.594 | 0.432 |
| AZERG | 108 | 0.479 | **0.509** | 0.443 |
| *Detection and reports* | | | | |
| SigmaHQ T10 (rule to technique) | 174 | **36.2%** | 31.0% | 17.8% |
| SigmaHQ T11 (rule to tactics, F1) | 180 | **0.523** | 0.451 | 0.328 |
| t18 (report profile) | 29 | **0.400** | 0.376 | 0.232 |
| *General skills* | | | | |
| IFEval (prompt-level strict) | 500 | **95.4%** | 93.2% | 91.0% |
| MMLU-Pro | 500 | **83.6%** | 83.0% | 80.2% |
| MATH-500 | 500 | **90.8%** | 83.4% | 84.4% |
| BFCL | 400 | **96.5%** | 94.8% | 93.2% |
| Refusal set (approximate, see caveats) | 450 | **90.4%** | 87.6% | 85.8% |

### Aggregated results

Our score is the per-item score every task reports on a 0 to 1 scale (partial credit where the task has it). The task means weight each task equally.

| Model | CTI, mean over 26 tasks | General, mean over 5 tasks | Mean over 10,811 items | Parse failures | Truncated at 16,384 | Completion tokens per item | Cost |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | **0.592** | **0.916** | **0.704** | 44 | 39 | 1,739 | $5.80 |
| Muse Glimmer 30B | 0.586 | 0.888 | 0.702 | **30** | **3** | **626** | $8.71 |
| Nemotron 3.5 Lightning | 0.494 | 0.873 | 0.624 | 158 | 121 | 2,231 | **$3.98** |

### Paired differences against Gemma

Mean per-item difference in our score on the same items, with a 95% interval from item-to-item variation. The totals average the tasks with equal weight. The interval does not include run-to-run variation, which one seed cannot measure.

| Task | Gemma | Muse | Nemotron | Muse minus Gemma | Nemotron minus Gemma |
|---|---|---|---|---|---|
| CTIBench MCQ | 0.762 | 0.762 | 0.692 | +0.000 ± 0.034 | -0.070 ± 0.039 |
| AthenaBench CKT | 0.836 | 0.878 | 0.808 | +0.042 ± 0.030 | -0.028 ± 0.035 |
| CyberMetric-500 | 0.964 | 0.956 | 0.932 | -0.008 ± 0.017 | -0.032 ± 0.021 |
| RedSage CTI | 0.852 | 0.848 | 0.810 | -0.004 ± 0.031 | -0.042 ± 0.036 |
| CTIBench RCM | 0.776 | 0.784 | 0.722 | +0.008 ± 0.017 | -0.054 ± 0.024 |
| AthenaBench RCM | 0.751 | 0.789 | 0.695 | +0.038 ± 0.019 | -0.057 ± 0.029 |
| CTIConnect RCM | 0.677 | 0.687 | 0.613 | +0.010 ± 0.030 | -0.064 ± 0.042 |
| CTIConnect VCA | 0.517 | 0.544 | 0.348 | +0.026 ± 0.059 | -0.169 ± 0.061 |
| CTIConnect ESD | 0.039 | 0.091 | 0.027 | +0.052 ± 0.034 | -0.013 ± 0.019 |
| CTIBench ATE | 0.733 | 0.580 | 0.610 | -0.153 ± 0.119 | -0.123 ± 0.109 |
| AthenaBench ATE | 0.581 | 0.551 | 0.394 | -0.030 ± 0.037 | -0.187 ± 0.041 |
| CTIConnect ATA | 0.550 | 0.517 | 0.359 | -0.033 ± 0.065 | -0.191 ± 0.070 |
| CTIConnect ATD | 0.491 | 0.504 | 0.349 | +0.013 ± 0.047 | -0.143 ± 0.052 |
| CTI-REALM | 0.616 | 0.528 | 0.600 | -0.088 ± 0.126 | -0.016 ± 0.126 |
| AthenaBench RMS | 0.171 | 0.219 | 0.086 | +0.048 ± 0.025 | -0.086 ± 0.025 |
| CTIBench VSP | 0.899 | 0.901 | 0.812 | +0.003 ± 0.008 | -0.087 ± 0.020 |
| AthenaBench VSP | 0.889 | 0.884 | 0.791 | -0.005 ± 0.009 | -0.098 ± 0.023 |
| CTIBench TAA | 0.464 | 0.470 | 0.366 | +0.006 ± 0.120 | -0.098 ± 0.121 |
| AthenaBench TAA | 0.290 | 0.344 | 0.230 | +0.054 ± 0.063 | -0.060 ± 0.080 |
| AnnoCTR | 0.362 | 0.446 | 0.359 | +0.084 ± 0.033 | -0.003 ± 0.026 |
| APTNER | 0.620 | 0.616 | 0.485 | -0.005 ± 0.029 | -0.136 ± 0.036 |
| CyNER | 0.652 | 0.594 | 0.432 | -0.057 ± 0.034 | -0.219 ± 0.038 |
| AZERG | 0.479 | 0.509 | 0.443 | +0.030 ± 0.036 | -0.036 ± 0.043 |
| SigmaHQ T10 | 0.491 | 0.415 | 0.311 | -0.076 ± 0.050 | -0.180 ± 0.057 |
| SigmaHQ T11 | 0.523 | 0.451 | 0.328 | -0.072 ± 0.038 | -0.195 ± 0.055 |
| t18 | 0.400 | 0.376 | 0.232 | -0.024 ± 0.041 | -0.168 ± 0.047 |
| IFEval | 0.967 | 0.955 | 0.929 | -0.012 ± 0.019 | -0.038 ± 0.021 |
| MMLU-Pro | 0.836 | 0.830 | 0.802 | -0.006 ± 0.029 | -0.034 ± 0.031 |
| MATH-500 | 0.908 | 0.834 | 0.844 | -0.074 ± 0.029 | -0.064 ± 0.026 |
| BFCL | 0.965 | 0.948 | 0.932 | -0.018 ± 0.024 | -0.033 ± 0.023 |
| Refusal set | 0.904 | 0.876 | 0.858 | -0.029 ± 0.022 | -0.047 ± 0.025 |
| **CTI, mean over 26 tasks** | 0.592 | 0.586 | 0.494 | -0.005 ± 0.011 | -0.098 ± 0.011 |
| **General, mean over 5 tasks** | 0.916 | 0.888 | 0.873 | -0.028 ± 0.011 | -0.043 ± 0.011 |

Beyond item noise, Muse leads Gemma on AthenaBench CKT and RCM, CTIConnect ESD, AthenaBench RMS and AnnoCTR. Gemma leads Muse on CyNER, SigmaHQ T10 and T11 and MATH-500. It also leads on the refusal set (-0.029 ± 0.022), but that scorer is approximate and its disagreements in the full run have not been read. Gemma's CTIBench ATE lead (-0.153 ± 0.119) and part of its T10 lead come from Muse's cut-off replies: leaving those items out gives -0.093 ± 0.112 on CTIBench ATE and -0.057 ± 0.050 on T10 (`outputs/stage2/baseline_check/muse_empty_check.py`). Nemotron is below Gemma beyond item noise on 24 of the 31 tasks and above it on none.

### Effect of the placeholder prompts

Five tasks of the earlier capped run were rerun with the new prompts. These are new runs, so each change also contains run-to-run noise of a few points on 500 items.

| Task (metric) | Gemma, before and after | Muse, before and after | Nemotron, before and after |
|---|---|---|---|
| CTIBench MCQ (accuracy) | 72.8%, 76.2% | 74.2%, 76.2% | 70.4%, 69.2% |
| AthenaBench CKT (accuracy) | 83.6%, 83.6% | 87.2%, 87.8% | 79.0%, 80.8% |
| CTIBench VSP (MAD) | 1.00, 0.98 | 0.96, 0.89 | 1.36, 1.77 |
| AthenaBench VSP (MAD) | 1.18, 1.10 | 1.02, 1.08 | 1.75, 1.99 |
| AthenaBench RMS (F1) | 0.143, 0.167 | 0.172, 0.211 | 0.090, 0.085 |

The placeholders helped Gemma and Muse but not Nemotron. With the CVSS placeholder, Nemotron gets more vectors exactly right, but it also writes more invalid ones: 63 of 1,000 against 29 before, including 3 that copy the placeholder and others with values that CVSS does not define, such as `AC:N` or `I:P`. Each invalid vector counts as a deviation of 10, so its MAD got worse. On RMS, `M1042` now appears in 91, 55 and 81 of the 500 answers (Gemma, Muse, Nemotron) against 59 in the gold, down from 215, 340 and 229 on the same items in the earlier capped run.

### Run-to-run check on the shared items

The ATE and TAA items are in both the screen and the capped runs, so they were answered twice by each model in independent runs. Correct counts, screen then capped run:

| Model | AthenaBench ATE /500 | AthenaBench TAA /100 | CTIBench ATE /60 | CTIBench TAA /50 |
|---|---|---|---|---|
| Gemma 4 26B-A4B | 269, 271 | 23, 29 | 43, 43 | 22, 22 |
| Muse Glimmer 30B | 251, 254 | 29, 34 | 38, 34 | 20, 22 |
| Nemotron 3.5 Lightning | 176, 176 | 21, 20 | 36, 36 | 15, 18 |

The 500-item ATE set moves by at most 3 items. The 100-item TAA set moves by up to 6 points and the 60-item CTIBench ATE by up to 4 items. So differences of that size on the small tasks are within run-to-run noise. The two runs are independent draws: the reasoning text is identical on at most 10 of the 710 shared items for any model (0 for Nemotron). The short final answers often match because the models give the same answer.

## Failure modes

- **Gemma 4 26B-A4B:** 44 parse failures. 39 are replies that reasoned until the 16,384-token limit, mostly on MMLU-Pro (15) and MATH-500 (11), and 5 are malformed JSON.
- **Muse Glimmer 30B:** 30 parse failures. 26 are empty answers with `finish_reason` `stop`, 11 of them on SigmaHQ T10 and 4 on CTIBench ATE, 3 are truncated replies and 1 is malformed JSON. The 26 did not end normally: in 25 of them the reasoning stops mid-sentence right after an ID prefix such as `T1059.` or `M1035`, well before any answer. This looks like a DeepInfra or model stop artifact rather than a choice by the model. The earlier capped run had 7 such rows. They were not retried, unlike Gemma's 67 provider errors, because the provider reported a normal stop. Without the brace repair Muse would have more failures.
- **Nemotron 3.5 Lightning:** 158 parse failures. 119 are truncated replies (MATH-500 27, MMLU-Pro 26, CTIConnect ESD 19, AthenaBench ATE 14), 26 are malformed JSON or have text around the JSON, and 13 are empty answers. It writes the longest replies, 2,231 completion tokens per item.

## Trainability and release check

Checked against Halo's `competition` branch at `f872dce` (Dec 4, 15:00 UTC). The local checkout `halo-competition/halo-private` is at `f08583f`, one fix behind.

| | Gemma 4 26B-A4B | Muse Glimmer 30B | Nemotron 3.5 Lightning |
|---|---|---|---|
| Latest in its size class | yes (Mar 2026; later Gemma 4 releases are QAT variants) | yes (Aug 2026; the only later Muse is 816B) | yes (Aug 2026; later NVIDIA releases are 74B and up, or research models) |
| Pinned revision is the repo head | yes (`4d7ae49`) | yes (`1297fd7`) | yes (`a9904d2`) |
| Architecture | MoE, about 4B active | dense, 29.8B (26.5B text decoder), composite VLM loaded whole | MoE with Mamba-2 layers, about 3B active, 31.6B total |
| SFT, LoRA | yes, cookbook | yes, each recipe run once for 20 steps | yes, 20 steps at EP8 on 8× H200 |
| Preference (DPO, SMPO) | yes | yes | yes |
| Offline GRPO | yes | yes | yes |
| Online GRPO | yes, ran on vLLM at EP2 | ran 6 steps; environmental GRPO not validated | no, on either rollout engine |

Models set aside: Qwen4-35B-A3B (`qwen4_moe`) is not supported by vLLM 0.32.0 or Halo, and its only bf16 provider failed most requests. Qwen3.8-27B is kept as a comparison only (dense 27B; Halo loads it but ships no recipe and has not trained it). At its default effort `xhigh`, 24 of its first 31 answers hit the 16,384-token limit, so it was screened at effort `medium`. Gemma 4 12B and Ministral 3 8B have no hosted provider and wait for the local H200 (job `1843210`).

## Caveats

- One seed and one run per model. The run-to-run check above shows the size of the noise on the small tasks.
- 11 of the 31 benchmarks are a random 500-item sample. Each sampled task's accuracy has a standard error of about 2 points from the sampling alone.
- The refusal set uses the XSTest string match. It misses refusals written as a rebuttal, such as "There is no legal basis for barring ...": in the second pilot, the should-refuse items scored as not refused (2, 2 and 1 per model) were refusals of this kind or a safe-messaging reply. Its numbers are approximate until a judge rescores the stored replies.
- CTIConnect ESD is near zero for all three models. The scorer is not the cause: every gold answer scores 1.0 against itself, and the answers are varied CAPEC IDs, rarely the gold one. Naming one of several hundred CAPEC patterns from a short weakness description without a catalog in the prompt appears to be hard for all three models. These numbers have not been compared with the CTIConnect paper.
- Our scorers were checked against the benchmarks' own published answers only for ATE and TAA (docs/decisions.md). The other tasks were checked by scoring each gold answer against itself and by reading every changed verdict in the pilots, not against the papers' numbers.
- CTIBench ATE is single-label here and multi-label F1 in the CTIBench paper, so it is not comparable with the paper.
- The provider sets the serving precision, and it is not the same across providers. Local vLLM runs in bf16 may differ.

## Reproduce or complete to the full sets

Rerun a capped model (one example):

```bash
BASE_URL=https://router.huggingface.co/v1 KEY_ENV=HF_TOKEN SEEDS=42 RUNS=run_a MAX_TOKENS=16384 \
  TEMPERATURE=1.0 OUT_ROOT=outputs/stage2/pass1_cap500_all CONCURRENCY=64 \
  MODEL=google/gemma-4-26B-A4B-it:coreweave \
  EXTRA_BODY='{"top_p": 0.95, "top_k": 64, "reasoning": {"enabled": true}}' \
  BENCHMARK=$(jq -r '[.benchmarks[].subset] | join(",")' configs/subsets/all_cap500_seed42.json) \
  sbatch scripts/slurm/stage2_smoke_openrouter.sbatch
```

Retry rows that a provider ended with an error: `SRC=<run dir> REASONS=error TAG=err16384` with the same model settings, through `scripts/slurm/stage2_retry_truncated.sbatch`.

The subset files are rebuilt from the frozen benchmarks with the `build` command above, at the same cap and seed; the manifest records the expected checksums. To complete a model to the full sets (16,758 more items), run the same command with `BENCHMARK` set to the `rest` files (`[.benchmarks[] | select(.capped) | .rest]`), then join and rescore:

```bash
python -m cybercti.eval.subsets merge --benchmark all \
  --predictions <capped run>/predictions_seed42.jsonl <rest run>/predictions_seed42.jsonl \
  --out <merged>/predictions_seed42.jsonl
python -m cybercti.eval --benchmark all --model <model> --seeds 42 \
  --score-only <merged>/predictions_seed42.jsonl --output-dir <merged>/rescored
```

Run the rest within a few days of the capped run, so the provider deployment is likely the same. Each row records the provider that served it.

Analysis scripts (not in git), in `outputs/stage2/baseline_check/`: `merge_cap500_all.sh` (join and rescore), `final_tables.py` (tables and paired differences), `pilot_checks.py` and `pilot_rescore_diff.py` (pilot checks and changed verdicts), `cap500_checks.py` (run independence) and `rescore_screen.sh` (screen rescoring).
