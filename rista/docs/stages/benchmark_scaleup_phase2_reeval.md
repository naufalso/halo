# Benchmark scale-up Phase 2 and 3, task R: re-evaluation on the provisional benchmark

Status: in progress (Dec 10). Branch `naufalso/bsu2-reeval`. Outputs:
`$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval/` (not in git, not training data).

## What this task does

It scores existing models on the provisional benchmark builds (`v2-provisional`) that the kit's
assembler writes. Every model answers every item once (sampling seed 42). Each reply is saved and
scored offline. A later build needs new replies only for items whose (task, id, prompt sha256) has
none yet. A label change (a decisions file applied by the assembler) keeps the prompt, so it is
rescored from the saved replies without GPU.

## Code

- `scripts/bsu_reeval.py`: the driver. Subcommands:
  - `register`: write one write-once model record under `models/`.
  - `import`: take the replies of an earlier run, checked against that run's item files.
  - `pending`: list the items that still need a reply.
  - `ingest`: store the replies of a generation run.
  - `score`: score a build offline with the harness, then compute bootstrap intervals.
  - `compare`: compare scores with an earlier run's seed-42 summary.
  - `assemble`: run the kit's assembler from the command line.
  - `api-cost`: estimate the cost of the API models' pending items, without any call.
  - `index`: regenerate `models.yaml`.
- `scripts/slurm/bsu_reeval_generate.sbatch`: serves one model on 1 H200 with vLLM and generates
  replies on its pending items with `python -m cybercti.eval`, then ingests them. It does not run the
  harness `prepare` step and does not touch the old test ledger.
- `scripts/slurm/bsu_reeval_api.sbatch`: the same for the Nebius API models, on CPU, with the Stage 5
  cost guard (`scripts/stage5_api_guard.py`, shared Nebius ledger). It refuses to start without
  `APPROVED=1`.
- `scripts/slurm/bsu_reeval_add_after.sbatch`: chained `afterany` on a training job. It checks that
  the checkpoint is complete (config, trainer state, `model.safetensors.index.json` and every shard
  it names), registers the model, and queues its generation job with `--nice`. Used for MT-v2 (2 ep).
- `score --variant NAME:TASK:subset|cluster|id:V1,V2` adds a reported group: all items of the task
  but those named (`all|NAME`), the named items alone (`only|NAME`), and the first without known
  limits. `rescore.sh` reads the variants of a build from `variants/<build_id>.txt`.
- Tables and reports name tasks by readable alias (`TASK_NAMES` of the kit) and models by the
  aliases of `docs/model_aliases.md`, with the code or run ID in brackets.
- `tests/test_bsu_reeval.py` (12 tests) covers the readable names, the model aliases and the
  variants (by subset, cluster and item ID), and:
  - the prompt key;
  - the cluster fallbacks;
  - the refusal of MINERVA-trained models;
  - the item and cluster bootstrap with a fixed seed;
  - the groups for subsets, label source and known limits;
  - the CAPEC family pooling;
  - an import, pending and ingest round trip, including an API-error retry and a changed label;
  - the refusal of an unfinished checkpoint.

## Commands

Helper scripts in the output folder (they run the worktree's code through srun or sbatch):

```sh
R=$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval
bash $R/add_model.sh su_v3a $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/scaleup_sft_stage2_v3_full
bash $R/rescore.sh <build_id>            # offline, CPU; build_id frozen_capec for the CAPEC family
DEP=<running job> NICE=<n> bash $R/gen.sh <model> [sets]  # pending items, then the GPU job
NAME=<name> CKPT=<checkpoint> LANE_DEP=<gpu jobs> sbatch --dependency=afterany:<training job> \
    scripts/slurm/bsu_reeval_add_after.sbatch
```

`gen.sh` takes by default every build with a manifest, `frozen_capec` and `frozen_test_v1`, and
writes only the items the model has no reply for. `add_model.sh` refuses a checkpoint without
`config.json`, safetensors weights and `trainer_state.json`, and refuses the SFT-v3 candidates (see
the end of this file). It registers the model, submits its generation job on the default sets, and
queues one rescore per set after the job (`afterok`).

## Settings

Gemma models (base, R9, RL) are served as in `docs/stages/rista_reproduce.md` section 5.2:

- vLLM 0.32.0 from `.venv-vllm`, with `--reasoning-parser gemma4 --language-model-only`;
- thinking on, through `--default-chat-template-kwargs`;
- `--max-model-len 32768`, `--gpu-memory-utilization 0.90`, `--max-num-seqs 256` and server seed 0;
- for full checkpoints, the base snapshot's tokenizer and chat template;
- temperature 1.0, top-p 0.95, top-k 64, at most 16,384 new tokens, sampling seed 42 and 256
  concurrent requests.

Open models use the sampling and serving settings recorded in the `run_meta.json` of the run that
answered their test19 items (`ours_*` or `pairs_*` under
`CyberCTI-s5-eval/outputs/stage5/open_models/runs/`). These match the `cmp1_*` runs named in
`open_models/models.json`.

Changes from the harness:

- A served model is always named `ckpt`. The base model is served by its Hub ID and revision, as
  before.
- One sampling seed (42) instead of the three seeds of the Stage 5 test runs. The seed-42 replies
  of those runs are reused.
- The vLLM log goes to the generation folder.

Intervals are percentile bootstrap 95% intervals with 10,000 resamples and seed 20261210. t15 and
t18 use a cluster bootstrap by ATT&CK group, and t16 and t17 by CAPEC pattern. Clusters are resampled,
and each resample's score is the pooled item mean. The cluster is `meta.extra.cluster` when an item has
one. Frozen items fall back to `group_id` (t15), `target_group_id` (t18) or `meta.source_id` (t16 and
t17, `CAPEC-<n>`). Track B's new items use the same group IDs (`G1050`). The CAPEC family pools the
frozen t16 and t17 items and resamples patterns.

## Models

| Name | Route | Checkpoint or ID | Earlier replies reused |
| --- | --- | --- | --- |
| Gemma base [gemma_base] | local vLLM | google/gemma-4-26B-A4B-it @ 4d7ae498 | `eval/base_test` seed 42 (2,780 items) |
| MT-v1 + SFT-v2 [r9, RISTA] | local vLLM | `compare/r9_midsft_v2tok25label_ep2_full/checkpoint-894` | `eval/r9_midsft_v2tok25label_ep2_full_test` |
| MT-v1 + SFT-v2 + RL, 60 steps [rl_ck60] | local vLLM | `rl/runs/r9_dapo60/checkpoint-60` | `eval/rl_r9_dapo60_ck60_test` |
| MT-v1 + SFT-v2 + RL, 40 steps [rl_ck40] | local vLLM | `rl/runs/r9_dapo60/checkpoint-40` | none (all items generated, the frozen test included) |
| MT-v1 [r3_midtrain] | local vLLM | `compare/r3_midtrain_full/checkpoint-881` | `eval/r3_midtrain_test` (all frozen items; prompts identical) |
| MT-v2 [su_midtrain_1ep] | local vLLM | `compare/scaleup_midtrain_v2d_g30_full_wb/checkpoint-5077` (user request Dec 10) | none (3,482 items generated) |
| MT-v2 (2 ep) [su_midtrain_2ep] | local vLLM | `compare/scaleup_midtrain_v2d_g30_full_2ep/checkpoint-10154` (coordinator request Dec 10) | none (3,889 items generated after training job 1893743 ended) |
| 15 local open models | local vLLM | see `models.yaml` | `ours_*` / `pairs_*` test19 (3,734 items each) |
| gpt-oss-120b, Nemotron-3.5-Super, DeepSeek-V4.1-Flash, GLM-5.3-Flash | Nebius API | see `models.yaml` | `ours_*` test19 |

These models are not scored:

- No `minervagrpo` model. The driver refuses any name or path that matches `minerva` or `mgrpo`.
- SEVENLLM-14B is left out on the orchestrator's decision. Its recorded test19 run mixes replies at
  16,384 and 4,096 new tokens (2,024 items were rerun at 4,096), and its folder holds an unfinished
  replies file.

## Validation (no GPU)

`validate.sh` builds a frozen-only build of t01, t15, t16 and t17 with the kit's assembler. It then
scores base, R9 and RL ck60 from their imported seed-42 replies and compares the result with the
`per_seed["42"]` values of the earlier test runs. All 12 task means agree exactly (largest difference
0.000 points). For example, t01 base 48.22, R9 45.59 and RL ck60 47.97, and t15 base 14.53, R9 11.98
and RL ck60 13.33. Scores: `scores/validate_frozen_t01_t15_t16_t17/validate1/`.

## Builds

- `rv_b_20261210a` was assembled by this task, on the orchestrator's go-ahead, from Track B's final
  items (`track_B/run3/provisional_3`) and Track B's `known_limits.jsonl`. It holds 380 items:
  - Attribution (t15): 309 (258 frozen_v1, 50 new_attack_software_bundle, 1 new_attack_source_t15_existing, 30 with
    a known limit);
  - Actor profile (t18): 71 (20 frozen_v1, 35 new_attack_t18_dossier, 16 new_attack_campaign_dossier, 2 with a known
    limit).

  All labels are `source_original`.
- Later builds of Dec 10, each assembled with the kit from the frozen test files plus the new items
  named, and the known limits of Track B (and of Track A from d on):
  - `rv_b_20261210b` (475 items): adds Track B run4 (54 `new_attack_t18_recut8`, 41
    `new_attack_software_dossier`).
  - `rv_b_20261210c` (491): adds Track B run5 (9 `new_attack_software_dossier_nogroup`, 7
    `new_attack_t18_leftover`).
  - `rv_ab_20261210d` (999): adds Track A `hv/b1/final/items.jsonl` (229 `new_kev_ai_human_verified`
    CVE items, `ai_majority_pending_human`) and Track A's 3 t03 known limits (T1685).
  - `rv_abd_20261210e` (1,119): adds Track D `builds/full2/t19_new_test.jsonl` (67 Sigma rule
    writing items, 61 AI-translated). This is the build of the final results.
- `frozen_test_v1` (3,380 items, 17 tasks) and `frozen_capec` (frozen t16 and t17) are copies of
  frozen test files under the output folder. `delta_run5`, `delta_kev` and `delta_t19` hold copies
  of the new items of one track, used only to generate them for models whose earlier job was still
  running, so that no item was generated twice. Each has a README.

## Results

Scores are our scorer's mean per item in points. The value in brackets is the 95% bootstrap interval.
Full tables, with parse failures, API errors and truncations per group, are in
`scores/<build>/<stamp>/results.md` and `results.json`, and per-item scores in `item_scores.jsonl`.

### Final build rv_abd_20261210e (Track A, B and D), Dec 10

The build holds 1,119 items: the frozen test items of the six tasks with new items, plus

- Track A `new_kev_ai_human_verified`: 107 CVE→Technique (t01), 107 CVE→Primary impact (t02) and
  15 CVE→Secondary impact (t03) items. Labels are AI majority votes pending human review; t01 and
  t02 are trimmed to 82 and 83 after review, so these numbers will move.
- Track B: 51 new Attribution (t15) items and 162 new Actor profile (t18) items (run3, run4 and
  run5), with Track B's known limits.
- Track D: 67 new Sigma rule writing (t19) items, 61 of them AI-translated and pending review.

Track A's known limits mark 3 frozen CVE→Secondary impact (t03) items whose gold is T1685.
Every model answered every item once (seed 42); each model generated only the items it lacked.
The report variants of the build are in `variants/rv_abd_20261210e.txt`.

Gemma family and API models, mean points. The table gives means only; the 95% intervals of every
row are in `scores/table_final_gemma_api.md`. The AI-labelled and source-labelled split is not
repeated: for CVE→Technique (t01) to CVE→Secondary impact (t03) it equals the CVE subset and the
frozen items, for Sigma rule writing (t19) it equals "AI-translated only" and "without AI-translated",
and Attribution (t15) and Actor profile (t18) hold source labels only.

Note (Dec 12): the CVE "all" rows below hold 225 items, the 118 frozen ones plus 107 KEV items. Those 107 were later moved to `new_kev_ai_experimental`, outside every task mean, so the CVE task means are the frozen rows (n 118), not "all". `bsu_reeval.py compare` and `table` now default to the `task_mean` group, and print "all" as including experimental and pending items.

| Task | Group | n | Gemma base | MT-v1 | MT-v2 | MT-v2 (2 ep) | MT-v1 + SFT-v2 | + RL 40 | + RL 60 | gpt-oss-120b | Nemotron-3.5-Super | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVE→Technique (t01) | all | 225 | 63.9 | 52.2 | 55.4 | 60.6 | 61.2 | 63.0 | 63.6 | 56.1 | 64.4 | 61.5 | 50.0 |
| CVE→Technique (t01) | frozen_v1 | 118 | 48.2 | 37.4 | 39.1 | 43.7 | 45.6 | 46.1 | 48.0 | 44.9 | 49.5 | 45.0 | 37.7 |
| CVE→Technique (t01) | new_kev_ai_human_verified | 107 | 81.1 | 68.6 | 73.4 | 79.2 | 78.3 | 81.7 | 80.8 | 68.4 | 80.8 | 79.6 | 63.6 |
| CVE→Technique (t01) | without the CVE subset | 118 | 48.2 | 37.4 | 39.1 | 43.7 | 45.6 | 46.1 | 48.0 | 44.9 | 49.5 | 45.0 | 37.7 |
| CVE→Primary impact (t02) | all | 224 | 39.7 | 31.9 | 34.5 | 33.3 | 40.7 | 37.5 | 38.3 | 28.0 | 42.4 | 47.8 | 30.6 |
| CVE→Primary impact (t02) | frozen_v1 | 117 | 30.9 | 23.5 | 28.2 | 23.4 | 32.8 | 28.9 | 28.5 | 18.6 | 33.9 | 36.5 | 17.8 |
| CVE→Primary impact (t02) | new_kev_ai_human_verified | 107 | 49.3 | 41.1 | 41.3 | 44.0 | 49.3 | 46.9 | 49.2 | 38.2 | 51.7 | 60.2 | 44.6 |
| CVE→Primary impact (t02) | without the CVE subset | 117 | 30.9 | 23.5 | 28.2 | 23.4 | 32.8 | 28.9 | 28.5 | 18.6 | 33.9 | 36.5 | 17.8 |
| CVE→Secondary impact (t03) | all | 59 | 32.2 | 21.9 | 14.1 | 15.9 | 34.6 | 29.3 | 31.2 | 12.2 | 22.5 | 28.5 | 12.7 |
| CVE→Secondary impact (t03) | without known limits | 56 | 30.4 | 22.7 | 14.1 | 16.8 | 34.3 | 28.8 | 30.7 | 11.1 | 22.0 | 26.4 | 13.4 |
| CVE→Secondary impact (t03) | frozen_v1 | 44 | 18.2 | 10.9 | 11.4 | 5.5 | 20.2 | 13.2 | 17.0 | 5.9 | 8.9 | 16.6 | 5.2 |
| CVE→Secondary impact (t03) | frozen_v1 without known limits | 41 | 14.6 | 11.2 | 11.2 | 5.9 | 18.8 | 11.2 | 15.4 | 3.9 | 7.1 | 12.9 | 5.6 |
| CVE→Secondary impact (t03) | new_kev_ai_human_verified | 15 | 73.3 | 54.0 | 22.0 | 46.7 | 76.7 | 76.7 | 72.7 | 30.7 | 62.7 | 63.3 | 34.7 |
| CVE→Secondary impact (t03) | without the CVE subset | 44 | 18.2 | 10.9 | 11.4 | 5.5 | 20.2 | 13.2 | 17.0 | 5.9 | 8.9 | 16.6 | 5.2 |
| Attribution (t15) | all | 309 | 12.1 | 8.5 | 6.2 | 8.1 | 10.0 | 9.7 | 11.1 | 5.1 | 25.0 | 45.7 | 34.5 |
| Attribution (t15) | without known limits | 279 | 11.6 | 8.0 | 6.5 | 7.6 | 9.6 | 8.5 | 10.5 | 4.6 | 24.1 | 42.6 | 32.1 |
| Attribution (t15) | frozen_v1 | 258 | 14.5 | 10.2 | 7.4 | 9.7 | 12.0 | 11.6 | 13.3 | 6.1 | 29.8 | 52.5 | 41.3 |
| Attribution (t15) | frozen_v1 without known limits | 228 | 14.3 | 9.8 | 8.0 | 9.3 | 11.7 | 10.4 | 12.9 | 5.6 | 29.3 | 49.6 | 39.3 |
| Attribution (t15) | new_attack_software_bundle | 50 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.6 | 11.2 | 0.0 |
| Attribution (t15) | new_attack_source_t15_existing | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10.0 | 0.0 |
| Attribution (t15) | without the 20 unnameable-group items | 289 | 13.0 | 9.1 | 6.6 | 8.7 | 10.7 | 10.4 | 11.9 | 5.5 | 26.7 | 47.0 | 36.9 |
| Attribution (t15) | the 20 unnameable-group items | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 27.0 | 0.0 |
| Attribution (t15) | without known limits and the 20 unnameable-group items | 259 | 12.5 | 8.6 | 7.0 | 8.1 | 10.3 | 9.2 | 11.4 | 4.9 | 25.9 | 43.8 | 34.6 |
| Actor profile (t18) | all | 182 | 42.6 | 42.4 | 47.3 | 52.3 | 52.7 | 52.2 | 50.1 | 44.8 | 43.4 | 61.2 | 29.1 |
| Actor profile (t18) | without known limits | 180 | 42.6 | 42.2 | 47.1 | 52.2 | 52.6 | 52.1 | 49.9 | 44.8 | 43.2 | 61.1 | 29.0 |
| Actor profile (t18) | frozen_v1 | 20 | 39.6 | 37.5 | 52.5 | 51.2 | 50.6 | 48.0 | 52.3 | 40.1 | 44.6 | 64.4 | 20.3 |
| Actor profile (t18) | frozen_v1 without known limits | 18 | 39.0 | 35.5 | 50.8 | 49.3 | 49.6 | 46.4 | 51.4 | 39.5 | 42.7 | 62.9 | 18.1 |
| Actor profile (t18) | new_attack_campaign_dossier | 16 | 46.0 | 36.6 | 35.1 | 47.9 | 52.5 | 54.7 | 47.5 | 39.9 | 37.7 | 58.3 | 16.2 |
| Actor profile (t18) | new_attack_software_dossier | 41 | 48.9 | 46.2 | 55.5 | 62.1 | 58.8 | 59.5 | 63.0 | 54.8 | 51.0 | 69.2 | 37.1 |
| Actor profile (t18) | new_attack_software_dossier_nogroup | 9 | 33.5 | 54.7 | 35.2 | 34.0 | 48.4 | 50.6 | 44.0 | 42.2 | 41.9 | 55.2 | 12.7 |
| Actor profile (t18) | new_attack_t18_dossier | 35 | 42.5 | 39.3 | 46.0 | 50.6 | 51.2 | 49.7 | 46.5 | 42.6 | 40.8 | 58.6 | 26.9 |
| Actor profile (t18) | new_attack_t18_leftover | 7 | 20.0 | 31.4 | 25.1 | 25.2 | 19.9 | 19.9 | 19.9 | 20.0 | 15.3 | 19.7 | 19.9 |
| Actor profile (t18) | new_attack_t18_recut8 | 54 | 42.5 | 44.4 | 48.6 | 54.3 | 54.7 | 53.6 | 47.4 | 45.5 | 44.5 | 62.9 | 35.6 |
| Actor profile (t18) | without recut8 and software dossiers | 87 | 39.7 | 39.3 | 42.7 | 46.5 | 48.5 | 47.9 | 45.6 | 39.7 | 39.2 | 56.4 | 21.4 |
| Actor profile (t18) | recut8 + software dossiers only | 95 | 45.2 | 45.2 | 51.6 | 57.7 | 56.5 | 56.2 | 54.1 | 49.5 | 47.3 | 65.7 | 36.2 |
| Actor profile (t18) | without recut8 | 128 | 42.7 | 41.5 | 46.8 | 51.5 | 51.8 | 51.7 | 51.2 | 44.5 | 43.0 | 60.5 | 26.4 |
| Actor profile (t18) | without software dossiers | 141 | 40.8 | 41.3 | 45.0 | 49.5 | 50.9 | 50.1 | 46.3 | 41.9 | 41.2 | 58.9 | 26.8 |
| Actor profile (t18) | without no-group software dossiers | 173 | 43.1 | 41.7 | 48.0 | 53.3 | 52.9 | 52.3 | 50.4 | 44.9 | 43.5 | 61.6 | 30.0 |
| Actor profile (t18) | without leftover | 175 | 43.5 | 42.8 | 48.2 | 53.4 | 54.0 | 53.5 | 51.3 | 45.8 | 44.5 | 62.9 | 29.5 |
| Actor profile (t18) | without the run4 and run5 items | 71 | 42.5 | 38.2 | 45.4 | 50.2 | 51.3 | 50.4 | 48.4 | 41.3 | 41.1 | 60.2 | 22.7 |
| Actor profile (t18) | run4 and run5 items only | 111 | 42.7 | 45.1 | 48.6 | 53.7 | 53.5 | 53.4 | 51.1 | 47.0 | 44.9 | 61.9 | 33.3 |
| Sigma rule writing (t19) | all | 120 | 42.5 | 14.0 | 1.2 | 3.7 | 43.8 | 43.2 | 47.1 | 26.5 | 34.8 | 39.6 | 41.2 |
| Sigma rule writing (t19) | frozen_v1 | 53 | 52.5 | 16.7 | 1.7 | 5.2 | 55.6 | 51.6 | 59.8 | 26.2 | 34.2 | 35.2 | 53.4 |
| Sigma rule writing (t19) | new_ai_translated | 23 | 36.6 | 8.7 | 0.0 | 7.5 | 19.0 | 21.0 | 39.6 | 23.5 | 28.8 | 34.8 | 17.4 |
| Sigma rule writing (t19) | new_category_ai_translated | 38 | 35.0 | 15.6 | 1.6 | 0.0 | 45.5 | 48.1 | 40.2 | 32.9 | 38.4 | 51.0 | 41.1 |
| Sigma rule writing (t19) | new_download_source | 2 | 23.0 | 0.0 | 0.0 | 0.0 | 23.0 | 23.0 | 23.0 | 0.0 | 23.0 | 23.0 | 23.0 |
| Sigma rule writing (t19) | new_generator_change_source | 4 | 25.0 | 0.0 | 0.0 | 0.0 | 25.0 | 24.7 | 0.0 | 0.0 | 49.7 | 25.0 | 25.0 |
| Sigma rule writing (t19) | without AI-translated | 59 | 49.6 | 15.0 | 1.5 | 4.7 | 52.5 | 48.8 | 54.5 | 23.6 | 34.9 | 34.1 | 50.5 |
| Sigma rule writing (t19) | AI-translated only | 61 | 35.6 | 13.0 | 1.0 | 2.8 | 35.5 | 37.9 | 40.0 | 29.4 | 34.7 | 44.9 | 32.1 |

Notes on these numbers:

- For the Gemma family and the API models the CVE subset scores far above the frozen items
  (CVE→Technique (t01): 64 to 82 against 38 to 50). The gold classes differ: T1190 is the gold
  of 57 of the 107 subset items (53%) and of 28 of the 118 frozen items (24%). Part of the gap is
  this class mix; the AI labels may add to it, which the human review will show. Three small open
  models (Qwen3-8B with and without thinking, RedSage-Qwen3-8B) score slightly lower on the
  subset. Compare models within one subset, not across subsets.
- The 20 unnameable-group Attribution (t15) items (groups G1056, G1058 and G1050, absent from
  training) score 0 for every model except DeepSeek-V4.1-Flash (27.0). Nine frozen t15 items
  are about the same three groups; `all|no_unnameable_groups` in the results drops all 29, and
  the tables use the 20-item variant.
- The 7 leftover Actor profile (t18) items have one gold claim each. Observed: most replies score
  0.0667 (the scorer's precision 0.2 and recall 0.04, so F1 0.0667) or 1.0, and the G1058 item
  scores 1.0 for every model shown, Gemma base included. Why a miss gets precision 0.2 is not
  checked; this is passed to Track B.
- MT-v2 and MT-v2 (2 ep) have no SFT: their Sigma rule writing (t19) and CVSS v4.0 (t06) scores
  come from format failures (invalid or empty rules, unparsed vectors), as described below.
- No model has an API or scorer error on any item. Parse failures and truncations at the
  16,384-token limit are common for some models, on the new items as on the frozen ones:
  GLM-5.3-Flash (for example 40 of the 50 software bundles unparsed, 37 truncated), Qwen3.8-27B
  (Actor profile (t18) and Attribution (t15)), MiST-8B, MiST-30B-A3B (Actor profile (t18), 38 of
  the 54 re-cut items unparsed; it runs with a 16,384-token context), Llama-Primus-Reasoning
  (nearly all CVE items unparsed), RedSage-Qwen3-8B and Llama-Primus-Merged (Actor profile (t18)).
  The Foundation-Sec models and Llama-3.1-8B fail the Sigma rule format on nearly every item,
  frozen and new alike, so their 0.0 there is a format result. Per-group counts are in
  `results.md`.

All 22 local models, 4 API models: `scores/table_final_all_models.md` (build) and
`scores/table_final_frozen_all.md` (frozen test, 3,380 items). MT-v2 (2 ep) on the frozen test:

| Task | Gemma base | MT-v1 | MT-v2 | MT-v2 (2 ep) | MT-v1 + SFT-v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CVE→Technique (t01) | 48.2 | 37.4 | 39.1 | 43.7 | 45.6 |
| CVE→Primary impact (t02) | 30.9 | 23.5 | 28.2 | 23.4 | 32.8 |
| CVE→Secondary impact (t03) | 18.2 | 10.9 | 11.4 | 5.5 | 20.2 |
| CVE→CWE (t04) | 61.7 | 56.6 | 54.3 | 53.9 | 62.2 |
| CVSS v3.1 (t05) | 83.9 | 86.1 | 78.1 | 82.6 | 85.3 |
| CVSS v4.0 (t06) | 71.1 | 79.8 | 41.9 | 43.5 | 78.1 |
| KQL→Technique (t07) | 44.0 | 30.0 | 33.0 | 36.5 | 43.7 |
| SPL→Technique (t08) | 48.3 | 45.6 | 43.4 | 45.1 | 47.7 |
| Atomic→Technique (t09) | 20.5 | 30.2 | 37.6 | 37.2 | 23.8 |
| Procedure→Technique (t12) | 51.7 | 59.3 | 58.9 | 63.7 | 59.6 |
| Procedure→Tactics (t13) | 68.2 | 69.7 | 64.5 | 67.7 | 69.3 |
| Procedure→Mitigations (t14) | 19.8 | 38.5 | 39.7 | 44.4 | 54.2 |
| Attribution (t15) | 14.5 | 10.2 | 7.4 | 9.7 | 12.0 |
| CAPEC example→Pattern (t16) | 0.0 | 1.3 | 5.1 | 5.1 | 2.6 |
| CAPEC→CWE (t17) | 29.6 | 31.4 | 29.5 | 35.9 | 24.4 |
| Actor profile (t18) | 39.6 | 37.5 | 52.5 | 51.2 | 50.6 |
| Sigma rule writing (t19) | 52.5 | 16.7 | 1.7 | 5.2 | 55.6 |

CAPEC family (frozen t16 and t17 pooled, 70 items, cluster bootstrap over 29 patterns), all models:

| Model | Score (95% interval) |
| --- | --- |
| DeepSeek-V4.1-Flash | 40.0 (28.8-49.7) |
| GLM-5.3-Flash | 25.4 (17.7-33.5) |
| MiST-8B | 22.3 (15.4-28.5) |
| MT-v2 (2 ep) | 18.8 (13.3-23.8) |
| gpt-oss-120b | 18.5 (12.6-24.7) |
| Nemotron-3.5-Super | 17.7 (11.2-24.2) |
| MT-v2 | 15.9 (10.2-21.4) |
| RedSage-Qwen3-8B | 15.9 (10.4-21.7) |
| Muse-Glimmer-30B | 15.8 (11.5-19.8) |
| MT-v1 | 14.6 (9.3-19.7) |
| Gemma base | 13.1 (8.7-17.5) |
| MT-v1 + SFT-v2 | 12.3 (7.5-16.9) |
| MT-v1 + SFT-v2 + RL (60 steps) | 11.9 (7.8-16.1) |
| Foundation-Sec-8B-Reasoning | 11.8 (7.5-16.1) |
| MT-v1 + SFT-v2 + RL (40 steps) | 11.5 (6.7-16.4) |
| Nemotron-3.5-Lightning-30B-A3B | 11.3 (7.7-14.8) |
| MiST-30B-A3B | 10.3 (6.1-14.1) |
| Llama-3.1-8B-Instruct | 9.2 (5.4-13.1) |
| Qwen3-8B (thinking on) | 9.1 (3.1-17.0) |
| Foundation-Sec-8B-Instruct | 8.8 (5.2-12.6) |
| Foundation-Sec-1.1-8B-Instruct | 8.8 (5.6-12.4) |
| Qwen3.8-27B | 8.6 (5.6-11.6) |
| Qwen3.5-9B | 7.9 (4.3-11.9) |
| Qwen3-8B (thinking off) | 7.8 (4.3-12.0) |
| Llama-Primus-Merged | 7.7 (4.8-10.6) |
| Llama-Primus-Reasoning | 0.6 (0.0-1.8) |

Use of resources for the whole task: 55 GPU jobs, 6.97 H200-hours (`gpu_ledger.tsv`, end rows),
and 6.52 USD of Nebius calls for the four API models (2.38 on Track B run3, 0.06 for the guard
check, 1.88 on run4, 0.25 on run5, 0.98 on the CVE subset, 0.97 on Sigma rule writing).
The SFT-v3 candidates (su_v3a, su_v3b, su_v3split, su_v4) were not scored on Dec 10; see "SFT-v3 candidates (Dec 11)" at the end.

The sections below are the earlier, smaller builds of the same day.

### Build rv_b_20261210a (Track B), Gemma models and the API models

| Task | Group | n | Gemma base | MT-v1 + SFT-v2 [R9] | MT-v1 + SFT-v2 + RL [ck60] | MT-v1 + SFT-v2 + RL [ck40] | gpt-oss-120b | Nemotron-3.5-Super | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Attribution (t15) | all | 309 | 12.1 (8.3-17.0) | 10.0 (6.6-14.4) | 11.1 (7.4-15.8) | 9.7 (6.3-14.1) | 5.1 (2.9-8.1) | 25.0 (18.1-33.3) | 45.7 (37.1-55.1) | 34.5 (26.7-43.8) |
| Attribution (t15) | all, no known limit | 279 | 11.6 (7.7-16.5) | 9.6 (6.0-14.1) | 10.5 (6.9-15.4) | 8.5 (5.1-12.8) | 4.6 (2.4-7.4) | 24.1 (17.2-32.6) | 42.6 (34.6-51.7) | 32.1 (24.5-41.4) |
| Attribution (t15) | frozen_v1 | 258 | 14.5 (10.3-19.5) | 12.0 (8.1-16.5) | 13.3 (9.3-18.1) | 11.6 (7.7-16.1) | 6.1 (3.5-9.3) | 29.8 (22.9-37.5) | 52.5 (44.6-60.9) | 41.3 (33.9-49.0) |
| Attribution (t15) | new_attack_software_bundle | 50 | 0.0 (0.0-0.0) | 0.2 (0.0-0.6) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.6 (0.0-1.9) | 11.2 (0.0-25.4) | 0.0 (0.0-0.0) |
| Attribution (t15) | new_attack_source_t15_existing | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10.0 | 0.0 |
| Actor profile (t18) | all | 71 | 42.5 (37.3-47.2) | 51.3 (46.5-55.7) | 48.4 (43.2-53.4) | 50.4 (45.0-55.2) | 41.3 (36.1-45.5) | 41.1 (35.2-47.1) | 60.2 (55.1-64.4) | 22.7 (15.6-30.1) |
| Actor profile (t18) | all, no known limit | 69 | 42.4 (37.2-47.0) | 51.1 (46.3-55.5) | 48.0 (42.6-52.9) | 50.0 (44.5-54.9) | 41.2 (35.9-45.5) | 40.6 (34.2-46.4) | 59.7 (54.6-64.0) | 22.1 (15.0-29.6) |
| Actor profile (t18) | frozen_v1 | 20 | 39.6 (31.9-47.2) | 50.6 (44.0-57.2) | 52.3 (44.0-60.2) | 48.0 (38.1-57.4) | 40.1 (34.3-46.4) | 44.6 (35.8-52.8) | 64.4 (58.7-70.3) | 20.3 (7.1-35.5) |
| Actor profile (t18) | new_attack_t18_dossier | 35 | 42.5 (34.2-49.1) | 51.2 (44.0-57.0) | 46.5 (35.9-54.7) | 49.7 (40.3-57.3) | 42.6 (34.2-49.1) | 40.8 (30.6-48.9) | 58.6 (50.1-64.8) | 26.9 (16.4-38.3) |
| Actor profile (t18) | new_attack_campaign_dossier | 16 | 46.0 (37.7-55.0) | 52.5 (43.0-61.0) | 47.5 (42.0-50.9) | 54.7 (43.9-65.0) | 39.9 (24.6-46.7) | 37.7 (26.7-51.8) | 58.3 (43.6-68.2) | 16.2 (4.4-34.0) |

All labels in this build are `source_original`, so there is no AI-labelled group yet. Intervals use
a cluster bootstrap by group: 178 groups for t15 and 29 for t18 in the whole build, and 9 groups
for the 50 software bundles.

The software-bundle subset is near zero for every model. This is not a scorer fault. The replies
are valid JSON naming the wrong groups, and only DeepSeek-V4.1-Flash gets above 1 point.

GLM-5.3-Flash hit the 16,384-token limit on 68 of the 102 new items, and many of those replies
are empty. Its new-item scores therefore partly measure truncation.

### Frozen test set (frozen_test_v1, 3,380 items), Gemma family and mid-training models

`frozen_test_v1` is the 17-task Stage 3 test sample (cap 300 per task, rank rule seed 42) that
the open models answered in their test19 runs. Every model is scored on the same items. The
all-model table, 23 models, is `scores/table_frozen_all_models.md`.

| Task | n | Gemma base | MT-v1 [R3] | MT-v2 [su_midtrain_1ep] | MT-v1 + SFT-v2 [R9] | MT-v1 + SFT-v2 + RL [ck60] |
| --- | --- | --- | --- | --- | --- | --- |
| CVE→Technique (t01) | 118 | 48.2 (39.7-56.6) | 37.4 (29.4-45.5) | 39.1 (31.2-47.2) | 45.6 (37.1-54.2) | 48.0 (39.7-56.6) |
| CVE→Primary impact (t02) | 117 | 30.9 (23.6-38.4) | 23.5 (17.0-30.4) | 28.2 (21.3-35.2) | 32.8 (25.4-40.4) | 28.5 (21.6-35.7) |
| CVE→Secondary impact (t03) | 44 | 18.2 (8.6-28.6) | 10.9 (4.1-19.1) | 11.4 (5.2-18.6) | 20.2 (10.5-31.6) | 17.0 (8.2-27.3) |
| CVE→CWE (t04) | 300 | 61.7 (57.9-65.3) | 56.6 (52.7-60.3) | 54.3 (50.7-58.0) | 62.2 (58.4-66.0) | 64.5 (60.3-68.6) |
| CVSS v3.1 (t05) | 300 | 83.9 (82.1-85.6) | 86.1 (84.5-87.8) | 78.1 (75.1-81.0) | 85.3 (83.5-87.0) | 85.5 (83.5-87.3) |
| CVSS v4.0 (t06) | 300 | 71.1 (67.9-74.3) | 79.8 (77.7-81.8) | 41.9 (37.3-46.7) | 78.1 (75.4-80.7) | 81.7 (79.6-83.8) |
| KQL→Technique (t07) | 300 | 44.0 (39.2-48.8) | 30.0 (25.8-34.1) | 33.0 (28.9-37.3) | 43.7 (38.9-48.5) | 45.2 (40.4-50.0) |
| SPL→Technique (t08) | 300 | 48.3 (43.2-53.2) | 45.6 (40.7-50.4) | 43.4 (38.6-48.2) | 47.7 (42.8-52.6) | 50.1 (45.1-55.1) |
| Atomic→Technique (t09) | 300 | 20.5 (16.8-24.4) | 30.2 (25.9-34.7) | 37.6 (33.3-42.2) | 23.8 (19.6-28.1) | 24.9 (20.8-29.2) |
| Procedure→Technique (t12) | 300 | 51.7 (47.1-56.4) | 59.3 (54.5-64.2) | 58.9 (53.9-63.7) | 59.6 (54.8-64.4) | 61.3 (56.5-66.2) |
| Procedure→Tactics (t13) | 300 | 68.2 (64.2-72.2) | 69.7 (65.6-73.8) | 64.5 (59.7-69.2) | 69.3 (64.8-73.6) | 71.6 (66.9-76.3) |
| Procedure→Mitigations (t14) | 300 | 19.8 (16.9-22.8) | 38.5 (34.9-42.1) | 39.7 (36.4-43.0) | 54.2 (50.3-58.1) | 59.9 (55.9-63.8) |
| Attribution (t15) | 258 | 14.5 (10.3-19.5) | 10.2 (6.5-14.6) | 7.4 (4.4-11.0) | 12.0 (8.1-16.5) | 13.3 (9.3-18.1) |
| CAPEC example→Pattern (t16) | 39 | 0.0 (0.0-0.0) | 1.3 (0.0-4.3) | 5.1 (0.0-11.2) | 2.6 (0.0-6.6) | 2.6 (0.0-6.6) |
| CAPEC→CWE (t17) | 31 | 29.6 (20.2-39.2) | 31.4 (20.9-41.7) | 29.5 (20.7-38.6) | 24.4 (14.9-34.2) | 23.7 (16.2-31.8) |
| Actor profile (t18) | 20 | 39.6 (31.9-47.2) | 37.5 (25.2-49.5) | 52.5 (44.1-60.0) | 50.6 (44.0-57.2) | 52.3 (44.0-60.2) |
| Sigma rule writing (t19) | 53 | 52.5 (39.6-65.2) | 16.7 (7.4-26.4) | 1.7 (0.0-5.1) | 55.6 (42.4-68.1) | 59.8 (47.1-72.3) |

Intervals for t15 to t18 use a cluster bootstrap.

CAPEC family (frozen t16 and t17 pooled, 70 items, cluster bootstrap over 29 patterns):

| Gemma base | MT-v1 [R3] | MT-v2 [su_midtrain_1ep] | MT-v1 + SFT-v2 [R9] | MT-v1 + SFT-v2 + RL [ck60] | MT-v1 + SFT-v2 + RL [ck40] |
| --- | --- | --- | --- | --- | --- |
| 13.1 (8.7-17.5) | 14.6 (9.3-19.7) | 15.9 (10.2-21.4) | 12.3 (7.5-16.9) | 11.9 (7.8-16.1) | 11.5 (6.7-16.4) |

MT-v2 [su_midtrain_1ep] is a mid-training checkpoint without SFT. Its low Sigma rule writing (t19) and CVSS v4.0 (t06) scores come from format
failures:

- Sigma rule writing (t19): 21 of 53 rules are invalid (missing logsource or title), 6 replies are empty after the
  reasoning is removed, and the valid rules rarely fire.
- CVSS v4.0 (t06): 20 parse failures. CVSS v3.1 (t05): 13.
- 56 of its 3,482 replies hit the token limit.

The frozen scores of base, R9, RL ck60 and four open or API models were checked against their
earlier runs (Qwen3.8-27B, Llama-3.1-8B, gpt-oss-120b, DeepSeek-V4.1-Flash, seed 42, same replies).
All per-task means agree exactly.

## GPU and API use

GPU ledger: `gpu_ledger.tsv`. Total for the task: 55 generation jobs, 1 H200 each, at most 4 at
once, 6.97 GPU-hours (sum of the end rows). Pending jobs were cancelled and re-queued three times
when new items arrived, before they started, so that each model generated the new items in the same
job; the ledger has a `cancel` row for each. Test ledger of this benchmark version: `test_ledger_v2p.jsonl` (the
old `_test_ledger.jsonl` is not written).

Nebius: the orchestrator approved up to 15 USD in total for the four API models over Track B and
Track A. Estimates from the token counts of their saved replies and the recorded prices:

- Track B alone: 2.01 USD (102 items per model).
- Track B plus Track A: 3.67 USD with 300 Track A items, 5.32 USD with 600.

Track B run (`gen/<model>/api_20261210T123225Z`, jobs 1898278 to 1898281, Dec 10, about 12:40 to
12:50 UTC):

- All four models answered all 102 new items, with no API errors. Every reply has a usage field.
- Spend, from the usage fields of the replies at the recorded prices: 2.38 USD in total.

| Model | Prompt tokens | Completion tokens | USD |
| --- | --- | --- | --- |
| gpt-oss-120b | 76,112 | 158,279 | 0.11 |
| Nemotron-3.5-Super | 75,822 | 834,004 | 0.77 |
| DeepSeek-V4.1-Flash | 73,718 | 657,908 | 0.81 |
| GLM-5.3-Flash | 69,647 | 1,352,037 | 0.69 |

The cost guard did not see this run. `stage5_api_guard.py` reads only folders named t1, cti, general,
dev, test19 or final, and this run wrote its replies to `out/`. So the guard counted 0 calls, and the
run cap of 1.5 USD per model was not enforced. The spend stayed close to the estimate (2.38 against
2.01 USD).

- The API script now writes to `test19/` (commit e35e519).
- Correction rows with the real spend were appended to the shared ledger
  (`CyberCTI-s5-eval/outputs/stage5/open_models/api_ledger.jsonl`, run
  `api_20261210T123225Z_correction`).
- Note for the ledger owner: the Dec 6 `ours_*` Nebius rows in that ledger also show 0.0 USD, so the ledger likely undercounts
  earlier spend. Those rows were not changed.

Guard check before the later runs (`gen/<model>/apicheck_20261210T135141Z`, 2 items per model): all
8 calls appear in each run's `api_cost_log.jsonl` and in the shared ledger, and the guard's Nebius
running total rose from 26.5919 to 26.6086 USD. The guard reads the `.partial` predictions file,
which the harness flushes after every reply, so a run cap acts during a run: in the 93-item runs,
12 of 14 (Nemotron-3.5-Super) and 31 of 33 (GLM-5.3-Flash) cost-log rows before the end already
show calls.

Nebius runs after the fix, each with its own run cap, all without API errors:

| Run | Items per model | USD (4 models) |
| --- | ---: | ---: |
| Guard check | 2 | 0.06 |
| Track B run4 (Actor profile (t18)) | 93 | 1.88 |
| Track B run5 (Actor profile (t18)) | 16 | 0.25 |
| Track A CVE subset | 229 | 0.98 |
| Track D Sigma rule writing (t19) | 67 | 0.97 |

Total for the task, the run3 run included: 6.52 USD of the 15 USD approved.

Tasks are named by readable alias with the code in brackets (user request Dec 10); the driver takes the names from `TASK_NAMES` in `src/cybercti/benchlabel/sheets.py`.

Models are named by the aliases of `docs/model_aliases.md` in the main checkout (coordinator rule Dec 10), with the run ID in brackets. The SFT-v3 candidates (su_v3a, su_v3b, su_v3split, su_v4) are not scored on any test set until the dev-based choice is in `docs/decisions.md`; `add_model.sh` refuses them unless REGISTER_ONLY=1 or SELECTION_DONE=1. On Dec 11 the coordinator lifted this hold for su_v3a_ep2, su_v3a, su_v3b and su_v4 (reporting only).

## SFT-v3 candidates (Dec 11)

The coordinator asked for this run, which lifts the earlier hold for four models: su_v3a_ep2, su_v3a,
su_v3b and su_v4. su_v3split stays unscored. **These numbers are for reporting only and do not select a
model**: the model choice is made on dev (`docs/decisions.md`). **The new-item labels are not yet
human-verified.**

| Model | Run ID | Checkpoint under `CyberCTI-stage4/outputs/stage5/compare/` | Job | H200-hours |
| --- | --- | --- | --- | ---: |
| MT-v2 + SFT-v3 (S2 2 ep) | su_v3a_ep2 | `scaleup_sft_stage2_v3_ep2_full/checkpoint-3538` | 1913479 | 0.458 |
| MT-v2 + SFT-v3 | su_v3a | `scaleup_sft_stage2_v3_full/checkpoint-1769` | 1913481 | 0.449 |
| MT-v2 + K + SFT-v3 | su_v3b | `scaleup_sft_stage2_v3_kanneal_full/checkpoint-1769` | 1913483 | 0.458 |
| MT-v2 + SFT-v3 (Baseten traces) | su_v4 | `scaleup_sft_stage2_v4_full/checkpoint-1752` | 1913485 | 0.459 |

- Same settings as the other Gemma models. Sets: `frozen_test_v1`, `frozen_capec` and
  `rv_abd_20261210e`. One H200 per job, `--nice=200`, one lane (`afterany`).
- Every model answered all 3,889 items, with no API or scorer errors. GPU use: 1.82 H200-hours
  (`gpu_ledger.tsv`), which makes 59 jobs and 8.79 H200-hours for the whole task.
- Scoring: offline on CPU, the six models of the table, folders
  `scores/frozen_test_v1/20261211T040549Z`, `scores/rv_abd_20261210e/20261211T040756Z` and
  `scores/frozen_capec/20261211T040856Z` (commit 645ddf7). The MT-v1 + SFT-v2 and RL (60 steps) means and
  intervals equal those of the Dec 10 folders in every group.
- Table file: `scores/table_sftv3_single_20261211.md` (`table_sftv3_candidates_20261211.md` has the
  same numbers in two parts), built by `sftv3_table.py` in the output folder.
- The frozen-test mean is the unweighted mean of the 17 task means. Its interval resamples within each
  task, independently across tasks.

Reply counts over the 3,889 items:

| Model | Items | Parse failures | Truncations | API errors | Scorer errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| MT-v1 + SFT-v2 [R9] | 3889 | 47 | 46 | 0 | 0 |
| MT-v1 + SFT-v2 + RL [ck60] | 3889 | 66 | 62 | 0 | 0 |
| MT-v2 + SFT-v3 (S2 2 ep) | 3889 | 28 | 25 | 0 | 0 |
| MT-v2 + SFT-v3 | 3889 | 26 | 26 | 0 | 0 |
| MT-v2 + K + SFT-v3 | 3889 | 29 | 27 | 0 | 0 |
| MT-v2 + SFT-v3 (Baseten traces) | 3889 | 44 | 43 | 0 | 0 |

Points with 95% bootstrap intervals. Rows with group "frozen test" are the 3,380-item frozen test; the
rows after the mean are the final build and the CAPEC family.

Note (Dec 12): the CVE "all" rows below hold 225 items, the 118 frozen ones plus 107 KEV items. Those 107 were later moved to `new_kev_ai_experimental`, outside every task mean, so the CVE task means are the frozen rows (n 118), not "all". `bsu_reeval.py compare` and `table` now default to the `task_mean` group, and print "all" as including experimental and pending items.

| Task | Group | n | MT-v1 + SFT-v2 [R9] | MT-v1 + SFT-v2 + RL [ck60] | MT-v2 + SFT-v3 (S2 2 ep) | MT-v2 + SFT-v3 | MT-v2 + K + SFT-v3 | MT-v2 + SFT-v3 (Baseten traces) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVE→Technique (t01) | frozen test | 118 | 45.6 (37.1-54.2) | 48.0 (39.7-56.6) | 44.7 (36.4-53.1) | 47.4 (39.1-55.7) | 44.8 (36.4-53.4) | 49.9 (41.4-58.5) |
| CVE→Primary impact (t02) | frozen test | 117 | 32.8 (25.4-40.4) | 28.5 (21.6-35.7) | 34.1 (26.5-41.7) | 31.5 (24.3-39.1) | 30.1 (23.0-37.4) | 30.3 (23.1-37.7) |
| CVE→Secondary impact (t03) | frozen test | 44 | 20.2 (10.5-31.6) | 17.0 (8.2-27.3) | 11.6 (3.9-20.7) | 15.7 (6.1-26.4) | 9.5 (2.3-18.6) | 16.6 (7.7-26.8) |
| CVE→CWE (t04) | frozen test | 300 | 62.2 (58.4-66.0) | 64.5 (60.3-68.6) | 62.9 (58.9-66.7) | 62.3 (58.3-66.1) | 64.1 (60.3-67.9) | 64.3 (60.5-68.2) |
| CVSS v3.1 (t05) | frozen test | 300 | 85.3 (83.5-87.0) | 85.5 (83.5-87.3) | 85.5 (83.9-87.1) | 85.9 (84.3-87.5) | 85.4 (83.8-87.0) | 85.6 (83.9-87.2) |
| CVSS v4.0 (t06) | frozen test | 300 | 78.1 (75.4-80.7) | 81.7 (79.6-83.8) | 77.3 (74.6-79.9) | 78.0 (75.4-80.4) | 78.6 (76.1-81.1) | 79.5 (77.2-81.7) |
| KQL→Technique (t07) | frozen test | 300 | 43.7 (38.9-48.5) | 45.2 (40.4-50.0) | 43.6 (38.7-48.4) | 44.8 (39.9-49.6) | 41.8 (37.1-46.6) | 43.7 (38.9-48.7) |
| SPL→Technique (t08) | frozen test | 300 | 47.7 (42.8-52.6) | 50.1 (45.1-55.1) | 48.5 (43.4-53.4) | 49.3 (44.5-54.2) | 48.4 (43.5-53.3) | 51.1 (46.1-56.0) |
| Atomic→Technique (t09) | frozen test | 300 | 23.8 (19.6-28.1) | 24.9 (20.8-29.2) | 24.2 (20.0-28.5) | 22.9 (18.9-27.1) | 22.5 (18.5-26.6) | 22.4 (18.4-26.5) |
| Procedure→Technique (t12) | frozen test | 300 | 59.6 (54.8-64.4) | 61.3 (56.5-66.2) | 59.2 (54.4-63.9) | 57.9 (53.2-62.7) | 59.8 (55.0-64.5) | 58.9 (54.1-63.8) |
| Procedure→Tactics (t13) | frozen test | 300 | 69.3 (64.8-73.6) | 71.6 (66.9-76.3) | 72.7 (68.3-77.0) | 69.4 (65.0-73.8) | 68.4 (63.9-72.9) | 70.5 (66.1-75.0) |
| Procedure→Mitigations (t14) | frozen test | 300 | 54.2 (50.3-58.1) | 59.9 (55.9-63.8) | 55.0 (50.9-59.0) | 51.8 (47.8-55.8) | 54.0 (49.9-58.0) | 47.4 (43.3-51.3) |
| Attribution (t15) | frozen test | 258 | 12.0 (8.1-16.5) | 13.3 (9.3-18.1) | 14.7 (10.3-19.7) | 14.1 (9.8-18.9) | 12.0 (8.0-16.6) | 11.1 (7.2-15.5) |
| CAPEC example→Pattern (t16) | frozen test | 39 | 2.6 (0.0-6.6) | 2.6 (0.0-6.6) | 3.8 (0.0-8.1) | 0.0 (0.0-0.0) | 3.8 (0.0-8.8) | 0.0 (0.0-0.0) |
| CAPEC→CWE (t17) | frozen test | 31 | 24.4 (14.9-34.2) | 23.7 (16.2-31.8) | 23.2 (15.3-32.0) | 29.0 (18.0-39.8) | 26.5 (16.9-36.3) | 29.7 (20.2-39.4) |
| Actor profile (t18) | frozen test | 20 | 50.6 (44.0-57.2) | 52.3 (44.0-60.2) | 47.2 (39.2-55.0) | 48.1 (42.2-54.6) | 47.3 (40.5-54.1) | 46.8 (41.8-52.3) |
| Sigma rule writing (t19) | frozen test | 53 | 55.6 (42.4-68.1) | 59.8 (47.1-72.3) | 48.8 (35.9-61.7) | 53.8 (41.0-66.7) | 45.3 (32.6-58.4) | 51.8 (38.9-65.1) |
| Frozen-test mean (17 tasks, equal weight) | frozen test mean | 3380 | 45.2 (43.6-46.8) | 46.5 (45.0-48.0) | 44.5 (43.0-46.1) | 44.8 (43.2-46.4) | 43.7 (42.2-45.2) | 44.7 (43.2-46.2) |
| CVE→Technique (t01) | all | 225 | 61.2 (55.2-67.2) | 63.6 (57.6-69.4) | 61.6 (55.8-67.5) | 63.7 (57.9-69.5) | 61.8 (55.9-67.7) | 65.7 (59.9-71.3) |
| CVE→Technique (t01) | frozen_v1 | 118 | 45.6 (37.1-54.2) | 48.0 (39.7-56.6) | 44.7 (36.4-53.1) | 47.4 (39.1-55.7) | 44.8 (36.4-53.4) | 49.9 (41.4-58.5) |
| CVE→Technique (t01) | new_kev_ai_human_verified | 107 | 78.3 (71.3-85.2) | 80.8 (73.8-87.6) | 80.3 (73.3-86.8) | 81.7 (74.8-88.2) | 80.5 (73.5-87.2) | 83.1 (76.4-89.3) |
| CVE→Technique (t01) | without the CVE subset | 118 | 45.6 (37.1-54.2) | 48.0 (39.7-56.6) | 44.7 (36.4-53.1) | 47.4 (39.1-55.7) | 44.8 (36.4-53.4) | 49.9 (41.4-58.5) |
| CVE→Primary impact (t02) | all | 224 | 40.7 (34.8-46.6) | 38.3 (32.8-44.1) | 41.6 (35.8-47.6) | 39.1 (33.3-44.9) | 39.8 (34.1-45.8) | 40.7 (34.9-46.6) |
| CVE→Primary impact (t02) | frozen_v1 | 117 | 32.8 (25.4-40.4) | 28.5 (21.6-35.7) | 34.1 (26.5-41.7) | 31.5 (24.3-39.1) | 30.1 (23.0-37.4) | 30.3 (23.1-37.7) |
| CVE→Primary impact (t02) | new_kev_ai_human_verified | 107 | 49.3 (40.7-58.1) | 49.2 (40.7-57.6) | 49.7 (41.0-58.5) | 47.3 (38.5-56.0) | 50.5 (42.0-59.2) | 52.1 (43.5-60.6) |
| CVE→Primary impact (t02) | without the CVE subset | 117 | 32.8 (25.4-40.4) | 28.5 (21.6-35.7) | 34.1 (26.5-41.7) | 31.5 (24.3-39.1) | 30.1 (23.0-37.4) | 30.3 (23.1-37.7) |
| CVE→Secondary impact (t03) | all | 59 | 34.6 (23.6-45.9) | 31.2 (20.7-42.0) | 27.3 (16.8-38.3) | 31.2 (20.0-42.9) | 24.9 (14.6-35.8) | 30.2 (19.5-41.2) |
| CVE→Secondary impact (t03) | without known limits | 56 | 34.3 (22.9-46.4) | 30.7 (20.0-42.0) | 26.6 (15.9-38.0) | 31.1 (19.8-43.2) | 24.5 (14.1-35.7) | 29.1 (18.2-40.4) |
| CVE→Secondary impact (t03) | frozen_v1 | 44 | 20.2 (10.5-31.6) | 17.0 (8.2-27.3) | 11.6 (3.9-20.7) | 15.7 (6.1-26.4) | 9.5 (2.3-18.6) | 16.6 (7.7-26.8) |
| CVE→Secondary impact (t03) | frozen_v1 without known limits | 41 | 18.8 (8.8-30.0) | 15.4 (6.6-25.9) | 9.5 (2.4-18.5) | 14.4 (5.1-25.4) | 7.8 (0.5-17.1) | 14.1 (5.6-23.9) |
| CVE→Secondary impact (t03) | new_kev_ai_human_verified | 15 | 76.7 (53.3-93.3) | 72.7 (51.3-91.3) | 73.3 (53.3-93.3) | 76.7 (53.3-93.3) | 70.0 (50.0-90.0) | 70.0 (46.7-90.0) |
| CVE→Secondary impact (t03) | without the CVE subset | 44 | 20.2 (10.5-31.6) | 17.0 (8.2-27.3) | 11.6 (3.9-20.7) | 15.7 (6.1-26.4) | 9.5 (2.3-18.6) | 16.6 (7.7-26.8) |
| Attribution (t15) | all | 309 | 10.0 (6.6-14.4) | 11.1 (7.4-15.8) | 12.3 (8.4-17.3) | 11.7 (7.9-16.5) | 10.0 (6.5-14.5) | 9.3 (5.9-13.4) |
| Attribution (t15) | without known limits | 279 | 9.6 (6.0-14.1) | 10.5 (6.9-15.4) | 11.8 (7.9-16.7) | 11.2 (7.2-16.2) | 9.3 (5.8-13.6) | 9.2 (5.5-13.5) |
| Attribution (t15) | frozen_v1 | 258 | 12.0 (8.1-16.5) | 13.3 (9.3-18.1) | 14.7 (10.3-19.7) | 14.1 (9.8-18.9) | 12.0 (8.0-16.6) | 11.1 (7.2-15.5) |
| Attribution (t15) | frozen_v1 without known limits | 228 | 11.7 (7.6-16.4) | 12.9 (8.8-17.8) | 14.5 (10.0-19.5) | 13.7 (9.2-18.7) | 11.4 (7.4-15.9) | 11.2 (7.0-15.8) |
| Attribution (t15) | new_attack_software_bundle | 50 | 0.2 (0.0-0.6) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |
| Attribution (t15) | new_attack_source_t15_existing | 1 | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |
| Attribution (t15) | without the 20 unnameable-group items | 289 | 10.7 (7.2-15.1) | 11.9 (8.0-16.7) | 13.1 (9.1-18.1) | 12.6 (8.5-17.3) | 10.7 (7.0-15.2) | 9.9 (6.3-14.1) |
| Attribution (t15) | the 20 unnameable-group items | 20 | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |
| Attribution (t15) | without known limits and the 20 unnameable-group items | 259 | 10.3 (6.6-14.9) | 11.4 (7.5-16.3) | 12.7 (8.7-17.7) | 12.1 (7.9-17.0) | 10.0 (6.4-14.4) | 9.9 (6.1-14.2) |
| Actor profile (t18) | all | 182 | 52.7 (48.4-56.0) | 50.1 (44.6-54.4) | 50.2 (45.9-53.7) | 48.3 (43.9-51.8) | 47.6 (42.9-51.4) | 48.6 (44.0-52.3) |
| Actor profile (t18) | without known limits | 180 | 52.6 (48.2-56.0) | 49.9 (44.4-54.4) | 50.2 (45.7-53.7) | 48.2 (43.6-51.7) | 47.4 (42.6-51.2) | 48.5 (43.8-52.2) |
| Actor profile (t18) | frozen_v1 | 20 | 50.6 (44.0-57.2) | 52.3 (44.0-60.2) | 47.2 (39.2-55.0) | 48.1 (42.2-54.6) | 47.3 (40.5-54.1) | 46.8 (41.8-52.3) |
| Actor profile (t18) | frozen_v1 without known limits | 18 | 49.6 (42.5-56.3) | 51.4 (42.7-59.4) | 46.8 (38.4-54.9) | 47.0 (41.0-53.6) | 45.4 (38.9-51.9) | 45.4 (40.6-50.4) |
| Actor profile (t18) | new_attack_campaign_dossier | 16 | 52.5 (43.0-61.0) | 47.5 (42.0-50.9) | 51.6 (42.8-61.5) | 45.9 (42.2-48.3) | 47.6 (38.3-61.1) | 47.5 (37.0-58.2) |
| Actor profile (t18) | new_attack_software_dossier | 41 | 58.8 (54.2-65.4) | 63.0 (55.7-68.8) | 57.9 (51.8-64.6) | 53.5 (47.6-58.9) | 54.0 (46.5-59.7) | 55.5 (49.4-61.5) |
| Actor profile (t18) | new_attack_software_dossier_nogroup | 9 | 48.4 (37.3-56.0) | 44.0 (30.5-54.3) | 51.1 (44.1-59.7) | 38.9 (24.2-49.9) | 46.1 (37.9-53.9) | 39.2 (30.5-47.3) |
| Actor profile (t18) | new_attack_t18_dossier | 35 | 51.2 (44.0-57.0) | 46.5 (35.9-54.7) | 48.1 (40.3-54.0) | 49.4 (41.1-56.0) | 47.4 (39.5-53.5) | 48.4 (40.2-55.1) |
| Actor profile (t18) | new_attack_t18_leftover | 7 | 19.9 (6.3-46.7) | 19.9 (6.3-46.7) | 19.9 (6.3-46.7) | 19.9 (6.3-46.7) | 15.3 (6.3-33.0) | 19.9 (6.3-46.7) |
| Actor profile (t18) | new_attack_t18_recut8 | 54 | 54.7 (48.7-59.9) | 47.4 (41.4-53.3) | 50.3 (45.1-55.2) | 49.7 (44.8-53.5) | 47.3 (42.3-51.8) | 49.7 (43.5-55.0) |
| Actor profile (t18) | without recut8 and software dossiers | 87 | 48.5 (43.0-53.3) | 45.6 (40.0-50.8) | 46.6 (41.2-51.2) | 45.0 (39.6-49.7) | 44.7 (39.6-49.3) | 44.6 (39.3-49.3) |
| Actor profile (t18) | recut8 + software dossiers only | 95 | 56.5 (52.6-60.1) | 54.1 (47.4-59.5) | 53.6 (49.4-57.1) | 51.3 (47.2-54.7) | 50.2 (45.0-54.5) | 52.2 (48.0-56.0) |
| Actor profile (t18) | without recut8 | 128 | 51.8 (47.4-55.2) | 51.2 (45.0-55.8) | 50.2 (45.6-54.0) | 47.7 (43.0-51.5) | 47.7 (42.5-51.9) | 48.1 (43.3-52.0) |
| Actor profile (t18) | without software dossiers | 141 | 50.9 (45.6-55.2) | 46.3 (41.3-50.7) | 48.0 (43.1-52.1) | 46.8 (41.8-50.7) | 45.7 (41.0-49.6) | 46.6 (41.4-50.9) |
| Actor profile (t18) | without no-group software dossiers | 173 | 52.9 (48.5-56.5) | 50.4 (44.7-54.8) | 50.2 (45.5-53.9) | 48.8 (44.2-52.3) | 47.6 (42.7-51.6) | 49.1 (44.4-52.9) |
| Actor profile (t18) | without leftover | 175 | 54.0 (50.4-57.2) | 51.3 (46.3-55.4) | 51.4 (47.7-54.7) | 49.4 (45.5-52.6) | 48.9 (44.6-52.4) | 49.7 (45.7-53.1) |
| Actor profile (t18) | without the run4 and run5 items | 71 | 51.3 (46.5-55.7) | 48.4 (43.2-53.4) | 48.6 (43.5-53.2) | 48.3 (43.5-52.7) | 47.4 (42.5-52.1) | 47.7 (43.0-52.2) |
| Actor profile (t18) | run4 and run5 items only | 111 | 53.5 (48.2-57.3) | 51.1 (43.5-56.9) | 51.3 (45.9-55.2) | 48.3 (42.8-52.4) | 47.7 (41.7-52.3) | 49.1 (43.4-53.5) |
| Sigma rule writing (t19) | all | 120 | 43.8 (35.2-52.4) | 47.1 (38.7-55.7) | 41.2 (32.7-49.7) | 45.2 (36.7-53.8) | 39.2 (30.6-47.5) | 40.8 (32.2-49.6) |
| Sigma rule writing (t19) | frozen_v1 | 53 | 55.6 (42.4-68.1) | 59.8 (47.1-72.3) | 48.8 (35.9-61.7) | 53.8 (41.0-66.7) | 45.3 (32.6-58.4) | 51.8 (38.9-65.1) |
| Sigma rule writing (t19) | new_ai_translated | 23 | 19.0 (6.1-35.1) | 39.6 (21.7-58.9) | 26.9 (10.8-45.2) | 27.1 (11.3-44.9) | 24.8 (8.7-42.3) | 34.7 (17.3-56.3) |
| Sigma rule writing (t19) | new_category_ai_translated | 38 | 45.5 (30.5-61.2) | 40.2 (25.3-55.3) | 41.8 (26.8-56.8) | 44.9 (29.7-60.3) | 42.9 (27.9-57.9) | 31.8 (18.1-46.5) |
| Sigma rule writing (t19) | new_download_source | 2 | 23.0 (0.0-46.0) | 23.0 (0.0-46.0) | 23.0 (0.0-46.0) | 23.0 (0.0-46.0) | 0.0 (0.0-0.0) | 23.0 (0.0-46.0) |
| Sigma rule writing (t19) | new_generator_change_source | 4 | 25.0 (0.0-75.0) | 0.0 (0.0-0.0) | 25.0 (0.0-75.0) | 50.0 (0.0-100.0) | 25.0 (0.0-74.9) | 24.9 (0.0-74.8) |
| Sigma rule writing (t19) | without AI-translated | 59 | 52.5 (40.3-64.7) | 54.5 (42.5-66.7) | 46.3 (34.0-58.7) | 52.5 (40.2-64.9) | 42.4 (29.9-54.8) | 49.0 (36.7-61.7) |
| Sigma rule writing (t19) | AI-translated only | 61 | 35.5 (23.9-47.4) | 40.0 (28.1-52.0) | 36.2 (25.1-48.0) | 38.2 (26.5-49.8) | 36.1 (24.6-47.5) | 32.9 (21.5-44.3) |
| CAPEC family (t16+t17) | frozen_v1 t16+t17 | 70 | 12.3 (7.5-16.9) | 11.9 (7.8-16.1) | 12.4 (8.2-16.6) | 12.8 (7.7-17.8) | 13.9 (9.1-18.7) | 13.1 (8.7-17.6) |
