# Benchmark scale-up Phase 2 and 3, Track A: CVE→Technique (t01), CVE→Primary impact (t02), CVE→Secondary impact (t03)

Dec 10 2026. Branch `naufalso/bsu2-track-a`.

## Outcome

**The pilot failed rule (b), the calibration rule, under both prompts.**

- **Prompt v1:** the CVE→Technique (t01) majority matched the CTID exploitation set on 18 of 50 calibration CVEs (36%).
- **Prompt v3b:** it matched on 26 of 68 held-out CVEs (38.2%). The bar was 28 of 68 (40%).

Every other rule passed. As the orchestrator decided after the v1 pilot, there was no v4.

The fallback was first confirmed (no AI-labelled growth). Then the user decided on Dec 10 at 19:20: "if possible 200 items per task, 100 minimal". Track A took option 2 as a separate subset, `new_kev_ai_human_verified`, with every gold label a human decision:

- the labels follow the judges' reading of the CTID method, not CTID's KEV convention;
- scores are always given with and without the subset;
- the user accepted the gap to CTID, so no calibration bar applies to it.

The subset is drafted, gated and exported for review. See "Subset new_kev_ai_human_verified" below.

The v1 votes, the calibration votes, and the GLM-5.3 and Terra v3b votes stay on disk as an unverified research record, in no test file or sheet.

## Subset new_kev_ai_human_verified

Rules: `rules_hv.md`, written before the first new call. Item card: `hv/subset_card.json`, merged into every item's `meta.extra`. The card states:

- the held-out CTID agreement, CVE→Technique (t01) 26 of 68 (38%);
- that the labels follow the judges' convention, not CTID's KEV convention;
- that scores are given with and without the subset.

- **Method:** prompt v3b and the selected voters Sol, Nemotron 3 Ultra and DeepSeek V4 Pro, majority of three. The 50 KEV pilot CVEs reuse their v3b votes, with a slot filter that drops Terra and a check that every label carries exactly the three models.
- **Order:**
  - All 319 KEV candidates passed the subject gate (READY_SUBJECT, gate-v2).
  - CVEs were labelled in a seeded order: the 50 pilot CVEs first, then the other 269 stratified by NVD published month (`draw/hv_v1/`).
  - The stop rule was at least 102 new CVE→Technique (t01) and 103 new CVE→Primary impact (t02) items after the full gate, about 220 per task with the frozen items, a 10% margin.
  - The first batch of 70 new CVEs met it, so 120 CVEs are labelled and 199 KEV CVEs are left unlabelled.
- **New calls (210, batch 1):** usage on every call, 0 API errors, 0 content refusals, 1 parse failure (0.5%, DeepSeek V4 Pro), evidence ok 97.6% (Sol 100%, Nemotron 3 Ultra 95.7%, DeepSeek V4 Pro 97.1%). All four pass rules hold.

| Task (120 CVEs) | Unanimous | 2 of 3 | Split | Technique majority | "none" majority | No majority |
|---|---|---|---|---|---|---|
| CVE→Technique (t01) | 74 | 39 | 7 | 110 | 3 | 7 |
| CVE→Primary impact (t02) | 65 | 49 | 6 | 110 | 4 | 6 |
| CVE→Secondary impact (t03), 110 eligible | 76 | 31 | 3 | 15 | 92 | 3 |

- **Full gate** (gate-v2, `--track A --rule strict`), 235 draft items:
  - 229 pass and 6 fail on text;
  - the failures are 3 CVEs whose NVD description shares at least 0.2 of its 13-grams with a public benchmark (for example AthenaBench), one CVE→Technique (t01) and one CVE→Primary impact (t02) item each;
  - 24 passing items carry `text_overlap_minor`.

| Task | Gated items (pending review) | Frozen | After the seeded trim to 200 |
|---|---|---|---|
| CVE→Technique (t01) | 107 | 118 | up to 82 new |
| CVE→Primary impact (t02) | 107 | 117 | up to 83 new |
| CVE→Secondary impact (t03) | 15 | 44 | all kept (59) |

- **Items:** written through the kit writer to `hv/b1/final/items.jsonl`, with `label_source` `ai_majority_pending_human` and `human_review` pending. None is in a test file yet.
- **Trim:** after review, the accepted or corrected items are trimmed in the labelling order to 82 and 83 new items.
  - If a person rejects more than 25 CVE→Technique (t01) or 24 CVE→Primary impact (t02) items, the next CVEs in the seeded order are labelled.
  - A CVE→Secondary impact (t03) item is rebuilt or dropped if its CVE→Primary impact (t02) label is corrected or rejected.
- **Anchors:** drawn once with the kit (seed 20261210) over the subset's items, in `hv/anchors.json`.
  - 30 for CVE→Technique (t01) and 30 for CVE→Primary impact (t02).
  - 5 for CVE→Secondary impact (t03): a third of its 15 items, so not every item is blind.
  - The draw came after the votes, so which items are anchors depends on them.
- **Review sheets:** `review/new_kev_ai_human_verified/` (`review_A.xlsx`, `review_A.csv`, `review_A_anchors.csv`), with the `task_name` column. They hold:
  - 164 item rows;
  - 16 rows without a majority (7 for CVE→Technique (t01), 6 for CVE→Primary impact (t02), 3 for CVE→Secondary impact (t03)), for a person to decide;
  - 65 blind anchor rows.
- **Cost and review time:**
  - The 210 new calls cost 1.55 USD (Sol 0.24, Nemotron 3 Ultra 0.19, DeepSeek V4 Pro 1.13), about 0.022 USD per CVE.
  - The reused pilot votes cost about 1.05 USD.
  - Review time at about 6 minutes per CVE is 12 hours for 120 CVEs.

## Model aliases

| Alias | Model ID | Provider |
|---|---|---|
| Sol | gpt-6.2-sol | OpenAI |
| Terra | gpt-6.1-terra | OpenAI |
| DeepSeek V4 Pro | deepseek-ai/DeepSeek-V4-Pro-0813 | Baseten |
| GLM-5.3 | zai-org/GLM-5.3 | Baseten |
| Nemotron 3 Ultra | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B | Baseten |
| Muse Spark | muse-spark-1.3 | Meta |
| Muse Wonder | muse-wonder-1.0 | Meta |

## Voters and providers

- **Meta left track A.**
  - Under prompt v1, Muse Spark was asked about 56 distinct CVEs. It refused 24 of them on content (43%), with 31 refusal events: 24 refusal rows and 7 repeats logged as errors by the older kit. It voted on 32.
  - The substitute Muse Wonder refused 23 of 24.
  - A defensive-framing prompt v2 was refused by Muse Spark on 20 of 20 (0.94 USD).
  - Meta's track A spend in the ledger is 7.97 USD. Most of it is refused calls booked at the reserved worst case, which were probably not billed.
- **Track A had two providers:**
  - v1 pilot: V1 Sol (OpenAI), V2 Terra (OpenAI) and V3 DeepSeek V4 Pro (Baseten).
  - v3b pilot: the coordinator asked for a third model family, so two Baseten candidates for slot V2 ran on the same 168 CVEs, GLM-5.3 and Nemotron 3 Ultra. Terra was the fallback.
  - The selection rule was written in `pilot_rules_v3.md` before the calls. GLM-5.3 and Nemotron 3 Ultra both reached 30 of 68 on held-out CVE→Technique (t01). The tie went to the lower cost per vote, so V2 was Nemotron 3 Ultra.
  - The chosen v3b voters were Sol (OpenAI), Nemotron 3 Ultra (Baseten) and DeepSeek V4 Pro (Baseten): two providers, three model families.
- The voter config in this branch gains GLM-5.3 and Nemotron 3 Ultra. Their prices, below, were fetched live from baseten.co/pricing on Dec 10 at 12:34 UTC (`prices_20261210_v2cand/`).

| Model | Input | Cached input | Output (USD per million tokens) |
|---|---|---|---|
| GLM-5.3 | 1.40 | 0.14 | 4.40 |
| Nemotron 3 Ultra | 0.60 | 0.12 | 2.40 |

## Candidates and drops

- KEV: 324 NVD-eligible KEV CVEs published after the cutoff. 5 conservative Phase 1 join drops leave 319, and all 319 pass the subject gate.
- NVD tier 3: a pool of 7,713 CVEs, all passing the subject gate. 300 were selected with a fixed seed and a per-CNA cap of one third: VulDB 100, GitHub 96, VulnCheck 61, others 43.
- Pilot set: 50 stratified KEV CVEs, spread over 18 publication months and 50 distinct vendors. The other 269 KEV CVEs were for scale.
- Calibration set: the 118 frozen CVE→Technique (t01) test CVEs with CTID labels.
  - v1 pilot: 50 used as calibration.
  - v3b pilot: those 50 became the tuning set, a report line only. The other 68 became the held-out set that decides rule (b).
- `known_limits.jsonl` lists the 3 frozen CVE→Secondary impact (t03) test items whose gold is T1685: CVE-2023-0386, CVE-2025-31200 and CVE-2025-31201.
- Items written: none. The full gate (gate-v2, READY at 29b32a8) was not run, because no item was drafted.

## Prompts

- All 279 frozen test prompts rebuild byte for byte from the generator code: 118 for CVE→Technique (t01), 117 for CVE→Primary impact (t02) and 44 for CVE→Secondary impact (t03).
- **Prompt v1** (`trackA-ctid-v1`):
  - prefix sha256 48b12a4e, about 7,000 tokens;
  - one call per CVE per voter returns the exploitation technique, the primary impact and the secondary impact, each with a quoted evidence span;
  - it carries a condensed CTID method with ATT&CK 20.1 IDs and the list of 706 active techniques.
- **Prompt v3b** (`trackA-ctid-v3b`), prefix sha256 5b2bbeda, about 9,100 tokens. It is v1 plus:
  - the CTID KEV conventions, with an explicit order for the exploitation technique;
  - 9 worked examples taken only from frozen TRAIN rows.
  - No example CVE is a test, calibration or candidate CVE.
  - The conventions were shaped on the 50 tuning CVEs only.
  - A first v3 draft was replaced before any call: its examples contradicted the conventions, and its conventions quoted calibration wording.

## Pilot results

| Rule (pilot_rules.md, pilot_rules_v3.md) | v1: Sol, Terra, DeepSeek V4 Pro | v3b: Sol, Nemotron 3 Ultra, DeepSeek V4 Pro |
|---|---|---|
| 1 Usage on every call | pass (300 calls) | pass (504 calls: 168 CVEs, 3 voters) |
| 2 API errors at most 5% | 0% | 0% |
| 3 Parse failures at most 5% | 0% (11 re-asks, DeepSeek V4 Pro) | 0% |
| 4 Evidence ok at least 90% | 99.7% | 99.6% (502 of 504) |
| 5 CVE→Technique (t01) majority on KEV pilot, at least 70% | 94% | 96% |
| 5 CVE→Primary impact (t02) majority on KEV pilot, at least 60% | 94% | 92% |
| 5a CVE→Secondary impact (t03) split share under 60% | 7% of 43 eligible (go) | 4% of 46 eligible (go) |
| 6 (b) CVE→Technique (t01) majority in the CTID set, at least 40% | **18 of 50 (36%), fail** | **26 of 68 held-out (38.2%), fail** |
| 7 (c) projected spend within the sub-caps | pass | pass (OpenAI 3.2 of 62, Baseten 15.4 of 28 USD) |

For v3b, rules 1 to 4 are counted over all 504 calls of the three chosen voters, from the per-voter counts in `eval/v3b_select/v2_selection.json`: 0 API errors, 0 parse failures, and usage on every call. The evaluation file `eval/v3b_pilot_heldout/pilot_evaluation.json` counts only the KEV pilot and the held-out set, 354 calls, with the same result.

### Agreement on the 50 KEV pilot CVEs (v3b)

| Task | Unanimous | 2 of 3 | Split | Technique majority | "none" majority | Majority share |
|---|---|---|---|---|---|---|
| CVE→Technique (t01) | 34 | 14 | 2 | 48 | 0 | 96% |
| CVE→Primary impact (t02) | 26 | 20 | 4 | 46 | 0 | 92% |
| CVE→Secondary impact (t03), 46 eligible | 30 | 14 | 2 | 7 | 37 | 96% |

### Agreement with CTID

| Set | CVE→Technique (t01) in set | t01 exact first | CVE→Primary impact (t02) in set | t02 same parent | CVE→Secondary impact (t03) in set |
|---|---|---|---|---|---|
| v1, calibration 50 | 18/50 | 16 | 19/46 | 22/46 | 1/18 |
| v3b, tuning 50 (shaped v3, report only) | 26/50 | 26 | 20/46 | 25/46 | 1/18 |
| v3b, held-out 68 (decides) | 26/68 | 24 | 25/67 | 32/67 | 1/20 |

- These shares are an upper bound, because the judges may know the public CTID mappings.
- Before the calls, the gap to CTID in v1 was traced to a convention:
  - CTID's KEV mappings use T1068 and T1055 as exploitation techniques for privilege escalation, memory corruption and injection;
  - the judges answered T1190 for 13 of the 17 CVEs that CTID mapped that way.
- v3b raised agreement on the tuning set from 18 to 26 of 50. On the held-out set it reached 26 of 68 (38.2%). v1 never ran on the held-out 68, so there is no v1 baseline there.

### Agreement per voter (v3b, own first technique)

| Voter | Tuning CVE→Technique (t01) /50 | Held-out CVE→Technique (t01) /68 | Held-out CVE→Primary impact (t02) /67 | Held-out CVE→Secondary impact (t03) /20 | Evidence ok | Cost for 168 CVEs |
|---|---|---|---|---|---|---|
| Sol (V1) | 27 | 28 | 24 | 1 | 100% | 0.51 USD |
| Terra (V2 fallback) | 25 | 24 | 23 | 1 | 99.4% | 0.30 USD |
| DeepSeek V4 Pro (V3) | 26 | 26 | 25 | 1 | 100% | 2.63 USD |
| GLM-5.3 (V2 candidate) | 27 | 30 | 22 | 1 | 98.2% | 0.63 USD |
| Nemotron 3 Ultra (V2, chosen) | 20 | 30 | 25 | 1 | 98.8% | 0.38 USD |

- Post hoc check, computed after the verdict and not used for it: the held-out CVE→Technique (t01) majority is 27 of 68 with Terra as V2 and 27 of 68 with GLM-5.3. No V2 choice reaches 28.
- The rule failure does not depend on the V2 selection.

### CVE→Secondary impact (t03)

| Prompt and V2 | KEV pilot CVEs with a CVE→Secondary impact (t03) technique majority |
|---|---|
| v1 (Terra) | 3 of 50 (6%) |
| v3b (Nemotron 3 Ultra, chosen) | 7 of 50 (14%) |
| v3b (GLM-5.3) | 11 of 50 (22%) |
| v3b (Terra) | 8 of 50 (16%) |

- CTID gives a secondary impact for about 38% of KEV CVEs, and the judges mostly answer "none".
- On held-out CVEs with a CTID secondary impact, the CVE→Secondary impact (t03) majority matches for 1 of 20 (5%), and 15 of the 20 majorities are "none".
- The coordinator proposed a CVE→Secondary impact (t03) gate of 40% on this number. Per-voter held-out numbers for this task had already been seen at 13:13 UTC in an interim selection run, so the gate was not added to the rules. This number was seen before the rule was proposed (`note_t03_gate_20261210.md`).
- Reach for the coordinator's new target (CVE→Secondary impact (t03) from 44 to at least 100, so 56 new items):
  - At 14%, about 400 labelled CVEs are needed; at 22%, about 255.
  - The 319 KEV CVEs give about 45 at 14% and about 70 at 22%.
  - Reaching 100 would need tier 3 CVEs at an unmeasured yield; 200 is out of reach.
  - Under the fallback none of this growth happens; the figures are kept for the record.
- A selection focused on CVE→Secondary impact (t03) does not help:
  - A naive Bayes model on description keywords and CWE, fitted on 233 frozen CTID TRAIN CVEs (36.5% with a secondary impact), ranks the frozen test CVEs at AUC 0.54.
  - Its top third has a secondary-impact rate of 36% against 32% overall (`t03sel/t03_predictor.json`).

## Cost

| Provider | Track A spend (ledger, settled, after the subset) | Sub-cap |
|---|---|---|
| OpenAI | 1.61 USD | 62 |
| Meta | 7.97 USD (mostly refused calls booked at the reservation) | 62 |
| Baseten | 6.60 USD | 28 |

- Cost per CVE with the chosen v3b voters: OpenAI 0.0032 USD and Baseten 0.0178 USD.
- The scale run would have cost about 1.8 USD on OpenAI and 10.2 USD on Baseten for 569 CVEs.

## Label minutes (estimate from v3b KEV pilot agreement)

| Task | Minutes per item |
|---|---|
| CVE→Technique (t01) | 1.96 |
| CVE→Primary impact (t02) | 3.18 |
| CVE→Secondary impact (t03) | 3.39 |

## Tests

- The 62 track A and kit tests pass (`tests/test_ctid_judge.py`, `tests/test_ctid_judge_eval.py`, `tests/test_benchlabel_calls.py`, `tests/test_benchlabel_review.py`).
- The full suite has 29 failures. The same 29 fail at kit d642423 without track A code (`logs/pytest_kit_base.txt`).

## Paths

All paths are under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/track_A/`, which is not in git.

- Rules: `pilot_rules.md` (v1), `pilot_rules_addendum_20261210.md` (Meta and voters), `pilot_rules_v3.md` (v3b and V2 selection), `note_t03_gate_20261210.md`.
- Prompts: `prompt/prefix_trackA-ctid-v1.txt`, `prompt/prefix_trackA-ctid-v3b.txt` (the v3 draft and v2 are kept, unused or refused).
- Requests: `requests/` (v1 and v3b; `all168_v3b.jsonl`, `scale_kev_v3b.jsonl` and `scale_tier3_v3b.jsonl` were built but the scale files were never called).
- Votes:
  - v1: `pilot/`, `calibration/`, `pilot_v2terra/`, `calibration_v2terra/` and `v2_meta_test/`;
  - v3b: `v3b/main/` (Sol, Terra, DeepSeek V4 Pro), `v3b/glm/` (GLM-5.3) and `v3b/nemotron/` (Nemotron 3 Ultra).
  - Subset: `hv/votes/` (batch 1, 70 CVEs).
  - All votes are kept as they are, as the unverified research record. None is in a test file or review sheet.
- Evaluations: `eval/pilot_run1/` (v1), `eval/v3b_select/v2_selection.json`, `eval/v3b_pilot_heldout/` (verdict), `eval/v3b_pilot_tuning/` (report line), `eval/v3b_posthoc_v2/` (post hoc), `eval/v3b_pilot_yield_1317/` and `eval/meta_counts_dedup.txt` (Meta distinct counts).
- Selection: `select/`, `gate_subject_kev/`, `gate_subject_tier3_pool/`, `draw/gated_v1/`, `anchors.json` (CVE→Technique (t01) and CVE→Primary impact (t02) anchors), `known_limits.jsonl`, `t03sel/`.
- Subset: `rules_hv.md`, `gate_subject_kev_hv1/`, `draw/hv_v1/`, `requests/hv_rest_v3b.jsonl`, `hv/subset_card.json`, `hv/b1/` (labels, drafts, gate_full, final, stats), `hv/anchors.json`, `review/new_kev_ai_human_verified/`, and `hv/dry_pilot/` (a check run on the pilot votes alone).
- Code: `src/cybercti/data/ctid_judge.py`, `src/cybercti/data/ctid_judge_eval.py`, `scripts/bsu2_track_a.py`, `scripts/bsu2_track_a_votes.py` and their tests. Ad hoc analysis scripts are in the track folder's `scripts/`.
