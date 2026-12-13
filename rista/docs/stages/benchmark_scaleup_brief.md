# Benchmark test coverage scale-up: brief for the orchestrator (Dec 10)

Goal: grow the small test splits of our 19-task CTI benchmark (t01 to t19, cutoff 2025-07-01) to sizes that give reliable per-task scores, with gold labels that an AI judge proposes and a person verifies. Every task runs as its own parallel track.

Read first: `AGENTS.md`, `docs/stage3-data-record.md` (how the tasks, time split and decontamination work), `docs/02_tasks.md`, `docs/03_rewards.md`, `configs/tasks.yaml`, `docs/06_data_sources_and_licensing.md`, `data/manifests/sources.yaml`.

## Why the tests are small

Raw sources are current (ATT&CK 20.1, CWE, CAPEC and detection repositories fetched Dec 3 and 4, 2026), so a refresh adds nothing. Growth needs new post-cutoff sources or labelled items.

| Task | Test items | Track | New source or method |
|---|---|---|---|
| t01, t02, t03 CVE to ATT&CK (CTID method) | 118, 117, 44 | A | CISA KEV CVEs and other well documented CVEs published on or after 2025-07-01, labelled with the CTID CVE-to-ATT&CK methodology (exploitation technique, primary impact, secondary impact) |
| t15 attribution | 258 | B | Post-cutoff CISA, FBI and NSA joint advisories (US government work) and ATT&CK campaigns created on or after 2025-07-01 (v18 to v20.1): actor names masked, the actor is the answer |
| t18 cited actor profile | 20 | B | Groups and campaigns added or substantially changed in ATT&CK v18 to v20.1 after the cutoff |
| t16, t17 CAPEC | 39, 31 | C | No independent growth (CAPEC is undated, test is a fixed 10% of keys). More items per held-out pattern (example instances), scored with cluster bootstrap, and a reported "CAPEC" family score |
| t19 Sigma rule writing | 53 | D (later) | Post-cutoff Splunk detections and Atomic Red Team tests with attack logs; needs a log source, so audit only for now |
| t07 to t09 detections | 384 to 576 | E (optional) | Post-cutoff rules from other repositories, only where the licence allows redistribution |

Target: at least 300 test items per track where the sources allow it; at least 100 items for a task to be scored on its own, else it is reported inside its family.

## Labelling protocol: AI initial verdict, human verification

1. **Draft:** the strongest available model labels each candidate item. Use the providers in `.env` (OpenAI, Meta, Mistral, OpenRouter) and never print a key. Gemma and our own checkpoints are never judges (they are the models we score). Mistral runs at `--max-rps 4`. Use at least two strong models from different providers and store every verdict with model ID, provider, date, prompt version and the evidence it cites.
2. **Agreement routing:** when the models agree and the answer is grounded in the source text (quoted span or catalog entry), the item is marked `ai_agree` and gets a quick accept or reject. When they disagree, or the evidence is missing, it is marked `ai_disagree` and gets a full review with correction. Every gold item gets a human decision; there is no AI-only gold.
3. **Human verification:** a person accepts, corrects or rejects each routed item in a simple review sheet (item, source excerpt, AI verdicts, evidence). Record the reviewer and the decision. Report AI-human agreement (Cohen's kappa) per task.
4. **Gold:** only human-accepted or human-corrected labels become gold. AI verdicts are kept as metadata, never as gold on their own.
5. **Anchor sample:** per task, about 30 items are labelled blind by a person before they see the AI verdicts, to measure how much the AI draft anchors the reviewer.
6. **Provenance:** each item records its label source (`source_original` when the source itself gives the label, as CTID or ATT&CK do, or `ai_draft_human_verified`) and the drafting models; the dataset card names them.
7. **Never training data:** these labels and items are test only. They go on the training blocklist. Model outputs from OpenAI or Meta are never used as training data (project rule), and benchmark labels are not training data.

## Rules for every track

- No train or dev item ever moves to test; our models trained on them.
- New items are dated on or after 2025-07-01. Each passes the Stage 3 decontamination (13-gram, MinHash, exact) against all 31 public benchmarks and our test splits, and against every training set used by any model we will score.
- Text checks miss paraphrases: the mid-training corpus holds Gemma rewrites and web synthesis, so a rewritten post-cutoff KEV write-up or CISA advisory passes 13-gram and MinHash. Every item therefore also gets a **subject check**: its CVE ID, advisory ID, ATT&CK group or campaign ID and actor names (with aliases) against the same training sets and the web seeds. An item whose subject appears in training data is dropped.
- Training sets to check (resolve exact paths from `data/manifests/datasets.yaml`, `docs/stages/rista_reproduce.md` and the scale-up configs): mid-training corpus v1 (`corpus/v1-chat`) and v2 (`outputs/scaleup/midtrain_v2/final/v2d_g30/` and `v2d/`); SFT v2 (the data behind the reported models); scale-up SFT Stage 1 and Stage 2 in every built version (v3a now, v3 when it lands, including the CC-BY-SA Stage 2 and Stage 1 sets); RLVR v2 (`outputs/scaleup/rlvr_v2_final/b/`); the web seeds (`outputs/scaleup/web/full/raw_local_never_publish/seeds_tranche*.jsonl` and `outputs/scaleup/midtrain_v2/raw_local_never_publish/seeds_all_v2*.jsonl`, read locally, never copied out).
- New items must fit the existing item format and scorer of their task; otherwise they are a new task with its own scorer, and the audit says so.
- Licence check per source before collecting (`docs/06_data_sources_and_licensing.md`); only sources that allow redistribution of the item text.
- Paid API calls are budgeted per track with a ledger reserved before each call; stop the track on a missing usage field or an unexpected error rate.
- The existing frozen test files and `RISys-Lab/CyberCTI-Benchmarks` pins are not changed. New items form a new benchmark version.
- No Hub push without the user's approval.
- Repository rules: no Python on the login node (srun or sbatch on `prod`, account `$SLURM_ACCOUNT`), no deletions, commits on a benchmark branch based on `scaleup-v2` (the overlap scripts live there), plain sentences, no em dashes.

## Phases (all tracks in parallel)

1. **Audit (no spend):** per track, the candidate count from each source, how many survive the subject check against the training sets (this is the real ceiling; it may be far below 300), whether the web collection and ATT&CK-derived training rows excluded post-cutoff material, licence, fit with the existing scorer, expected label effort and API cost. Report to the coordinator.
2. **Pilot (after the user approves the budget):** about 50 items per track through the full protocol, including human verification; report kappa, rejection rate and cost per item.
3. **Scale:** tracks whose pilot passes grow to their target, then full decontamination, a scoring check with the existing scorers, base-model and current-model scores with bootstrap intervals, and a new benchmark version (dataset card, sources, licences, labelling protocol).

## Deliverables per track

Item files in the Stage 3 item schema (`cybercti.schema.Item`), the AI verdict file, the human review file, a report (counts, drops by reason, agreement, cost), tests for any new builder, and a worklog entry.

## Open items for the user

- API budget per provider for the pilot and the scale-up.
- Who does the human verification, and the review tool (a sheet, or the local data visualiser).
- Whether t20 (NER) and t21 (catalog MCQ) get test splits in the same version.
