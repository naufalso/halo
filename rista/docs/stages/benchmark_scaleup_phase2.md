# Benchmark test coverage scale-up: Phase 2 and 3 (Dec 10 2026)

Phase 2 (pilot) and Phase 3 (scale) of `docs/stages/benchmark_scaleup_brief.md`, approved by the user on Dec 10. This file records the decisions and the state of each track. The track reports hold the details:

| Part | Report |
|---|---|
| Labelling kit (ledger, votes, sheets, provisional items) | `docs/stages/benchmark_scaleup_phase2_kit.md` |
| Decontamination gate and training blocklist | `docs/stages/benchmark_scaleup_phase2_gate.md` |
| Track A: CVE→Technique (t01), CVE→Primary impact (t02), CVE→Secondary impact (t03) | `docs/stages/benchmark_scaleup_phase2_track_A.md` |
| Track B: Attribution (t15), Actor profile (t18) | `docs/stages/benchmark_scaleup_phase2_track_B.md` |
| Track D: Sigma rule writing (t19) | `docs/stages/benchmark_scaleup_phase2_track_D.md` |
| Track E: KQL→Technique (t07), stopped | `docs/stages/benchmark_scaleup_phase2_track_E.md` |
| CAPEC example→Pattern (t16) and CAPEC→CWE (t17) re-check | `docs/stages/benchmark_scaleup_phase2_track_C_recheck.md` |
| Re-evaluation | `docs/stages/benchmark_scaleup_phase2_reeval.md` |

Outputs are under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/` (not in git). Judge outputs and benchmark labels are test material only, never training data.

## Decisions

### From the user (Dec 10)

1. Judges: three votes per item, majority, then a human decision on every gold item. Caps over pilot and scale: OpenAI 90 USD, Meta 90 USD, Baseten 40 USD, enforced by a ledger reserved before each call. OpenAI is called directly, never through OpenRouter. No Gemma model or CyberCTI checkpoint is a judge.
2. Human verification by spreadsheet (.xlsx and .csv per track), with a blind anchor sheet of about 30 items per task without AI votes. openpyxl 3.1.5 and et_xmlfile 2.0.0 are installed in `outputs/benchmark_scaleup/pylib`, not in the shared venv.
3. Attribution (t15) and Actor profile (t18): content-level subject rule; software names count as content.
4. CVE tasks: a capped NVD tier 3 subset outside KEV is allowed; AI-labelled items are reported apart from CTID-labelled ones.
5. Sigma rule writing (t19): the 54 MB log download is approved; new Windows log categories are out of scope.
6. KQL→Technique (t07): permissive licences only. Later (17:30) stopped, see below.
7. No CTI NER (t20) or Cyber MCQ (t21) test split in this version.
8. The 3 frozen CVE→Secondary impact (t03) items with T1685 gold are a flagged known limit; training rows with post-cutoff technique IDs are listed for removal (`phase2/blocklist/`).
9. 17:30: the target per task is at least 100 test items and at most 200. KQL→Technique (t07, 576 items) does not grow. CVE→Technique (t01) and CVE→Primary impact (t02) grow to about 200 from KEV first; CVE→Secondary impact (t03) drives Track A's volume.
10. Actor profile (t18): both growth options, as separate subsets (54 re-cut group dossiers and 41 software dossiers with a "Target software" prompt).
11. Nebius: up to 15 USD for the four API models in the re-evaluation.
12. Model selection stays off the CTI test: the new SFT candidates are not scored on the CTI test or the provisional builds before the dev-based choice is written in `docs/decisions.md`. Reports use the model aliases of `docs/model_aliases.md` and readable task names.

### By the orchestrator (within the user's decisions)

- Voters: V1 OpenAI gpt-6.2-sol, V2 Meta muse-spark-1.3, V3 DeepSeek V4 Pro (0813) on Baseten, at the providers' own prices read on Dec 10 (`phase2/kit/prices_20261210/`).
- Meta's filter refused about 53% of the CVE prompts of the first prompt version and 20 of 20 of a reworded one. A refusal is recorded as `content_refused`, not an API error, and is settled at its reservation; a substitute fills the slot so each item keeps three votes. muse-wonder-1.0 refused 23 of 24 and left the substitute chain. Meta left Track A; Track A's second slot is a Baseten model (GLM-5.3 or Nemotron-3-Ultra) if one reaches the held-out calibration bar, otherwise OpenAI gpt-6.1-terra.
- Gate: overlap with frozen test items of other tasks is reported, not failed. A 13-gram-only hit fails at a containment of at least 0.2 against the best single row; below that the item passes and carries `text_overlap_minor` (scores are reported with and without such items). Exact and MinHash hits always fail. Frozen train and dev rows count as training.
- Gate content rule: a bare campaign or software ID of an object created after the cutoff counts only when the same training row also holds the object's name, an alias or one of the item's sentences (the hits were model reasoning that guessed IDs in a row). Names that are also ordinary words (Bookworm, Embargo, Havoc) still count.
- Track B left 5 software whose names are in training out of the novel-software list (decision 3 as written); no further iteration against gate results.
- Track A anchors are drawn once per task over all gated CVEs; CVE→Secondary impact (t03) anchors come from the t03 items that exist after the votes.
- Track A prompt v1 failed the CTID calibration bar (36% against 40%), because CTID's KEV mappings use T1068 and T1055 where the judges answered T1190. One revised prompt v3 (KEV conventions and examples from frozen train rows only) is judged on 68 held-out CTID CVEs; there is no v4.
- CVE tasks fallback, accepted by the coordinator: if v3 fails, no AI-labelled growth for any CVE task; CVE→Technique (t01, 118) and CVE→Primary impact (t02, 117) stay as they are; CVE→Secondary impact (t03, 44) is scored inside a CVE→ATT&CK family score with its known limits; the votes stay on disk as an unverified research record. If v3 passes on CVE→Technique but its held-out agreement with CTID on CVE→Secondary impact stays below 40%, t01 and t02 grow and t03 gets no new items.
- Track D's first fidelity pilot failed on mechanical rules (DeepSeek cut at 8,192 output tokens, a quote-length floor); one re-vote with 32,768 tokens and a whole-line evidence rule decides.
- CAPEC example→Pattern (t16) and CAPEC→CWE (t17): no growth (no CAPEC release after the cutoff; CVE-based items would add about 10 to 20 t16 items and 0 t17 items, since all t17 candidates are already CVE→CWE (t04) test items). They are reported as one CAPEC family (70 items) with a cluster bootstrap over patterns.

### Later decisions (Dec 10 evening)

13. CVE tasks: after prompt v3 also missed the CTID calibration bar (38.2%, 26 of 68 held-out CVEs), the user asked for "200 where possible, 100 minimal". Track A took option 2: a separate subset `new_kev_ai_human_verified` of post-cutoff KEV CVEs, with every gold label a human decision and the 38% held-out CTID agreement stated on the subset card. Voters: gpt-6.2-sol, Nemotron-3-Ultra and DeepSeek V4 Pro (Baseten).
14. Sigma rule writing (t19): B1 (AI-translated rules over the approved logs) approved; B2 (more Windows logs) approved for a download of at most 300 MB with a normal-pool rule. B2 used PowerShell 4104 and Security 4688 only, with a floor of 300 distinct normal behaviours.
15. Actor profile (t18): any route toward 200 reported; run5 added 9 software dossiers without a group and 7 leftover items (182 in all).
16. Usage: new workers on Sonnet medium unless the work needs judgment, no polling, messages batched, finished workers closed promptly.
17. Re-evaluation: MT-v2 (2 ep) added at low priority after its training job, in the same table as MT-v1 and MT-v2. SEVENLLM-14B left out.

## Final state (Dec 10, about 22:00)

Every new item is gated and exported for review; none is accepted yet. Counts after the human review can only fall.

| Task | Frozen test | New items (gated) | Planned after review | Label source | Review (estimate) |
|---|---:|---:|---:|---|---:|
| CVE→Technique (t01) | 118 | 107 | 200 (seeded trim to 82 new) | AI majority, then human (subset `new_kev_ai_human_verified`) | 12 h for Track A (120 CVEs) |
| CVE→Primary impact (t02) | 117 | 107 | 200 (trim to 83 new) | same | (in Track A) |
| CVE→Secondary impact (t03) | 44 | 15 | 59, scored in the CVE→ATT&CK family only | same | (in Track A) |
| Attribution (t15) | 258 | 51 | 309 | ATT&CK (source), human check | about 10.6 h for Track B (both tasks) |
| Actor profile (t18) | 20 | 162 (51 run3, 54 re-cut, 41 software, 16 run5) | 182 | ATT&CK (source), human check | (in Track B) |
| Sigma rule writing (t19) | 53 | 67 (6 source, 61 AI-translated) | 120 | pipeline (source) or AI majority, then human | about 9 to 10 h |
| KQL→Technique (t07) | 576 | 0 | 576 | | stopped |
| CAPEC example→Pattern (t16), CAPEC→CWE (t17) | 39, 31 | 0 | 70 as one CAPEC family | | |

Review sheets: `phase2/track_A/review/new_kev_ai_human_verified/`, `phase2/track_B/review/` (run3, t18_ext, run5), `phase2/track_D/review/full3/` (not `full2`, which shows the votes of 9 anchors). Each sheet holds a blind anchor sheet of about 30 items per task; reviewers label anchors before reading the track notes.

Judge spend (settled, USD): OpenAI 2.85 of 90 (A 1.61, D 1.03, E 0.21); Meta 9.60 of 90 (A 7.97, mostly refusals settled at their reservation; D 1.06; E 0.55; smoke 0.02); Baseten 9.49 of 40 (A 6.60, D 2.76, E 0.13). No open reservation. Nebius (re-evaluation): 6.52 of 15. GPU: 55 jobs, 6.97 H200-hours.

## Re-evaluation (build rv_abd_20261210e)

1,119 items (frozen CVE→Technique, CVE→Primary impact, CVE→Secondary impact, Attribution, Actor profile and Sigma rule writing items, plus the 229 CVE subset items, 213 Track B items and 67 Track D items), 22 local models and 4 Nebius models, one answer per item (seed 42). The labels of the new items are still AI or source labels before the human review, so these scores are provisional. Full tables with 95% intervals are in `docs/stages/benchmark_scaleup_phase2_reeval.md` and `phase2/reeval/scores/`.

Mean points, all items per task:

| Task | Gemma base | MT-v1 | MT-v2 | MT-v2 (2 ep) | MT-v1 + SFT-v2 | + RL (ck40) | + RL (ck60) | gpt-oss-120b | Nemotron-3.5-Super | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CVE→Technique (225) | 63.9 | 52.2 | 55.4 | 60.6 | 61.2 | 63.0 | 63.6 | 56.1 | 64.4 | 61.5 | 50.0 |
| CVE→Primary impact (224) | 39.7 | 31.9 | 34.5 | 33.3 | 40.7 | 37.5 | 38.3 | 28.0 | 42.4 | 47.8 | 30.6 |
| CVE→Secondary impact (59) | 32.2 | 21.9 | 14.1 | 15.9 | 34.6 | 29.3 | 31.2 | 12.2 | 22.5 | 28.5 | 12.7 |
| Attribution (309) | 12.1 | 8.5 | 6.2 | 8.1 | 10.0 | 9.7 | 11.1 | 5.1 | 25.0 | 45.7 | 34.5 |
| Actor profile (182) | 42.6 | 42.4 | 47.3 | 52.3 | 52.7 | 52.2 | 50.1 | 44.8 | 43.4 | 61.2 | 29.1 |
| Sigma rule writing (120) | 42.5 | 14.0 | 1.2 | 3.7 | 43.8 | 43.2 | 47.1 | 26.5 | 34.8 | 39.6 | 41.2 |
| CAPEC family (70) | 13.1 | 14.6 | 15.9 | 18.8 | 12.3 | 11.5 | 11.9 | 18.5 | 17.7 | 40.0 | 25.4 |

The MT rows have no SFT; their Sigma rule writing scores are format failures. Points to check before the scores are used:

1. The CVE subset scores 30 or more points above the frozen CVE items for the Gemma models and the API models. T1190 is the gold of 53% of the subset's CVE→Technique items against 24% of the frozen ones, so part of the gap is the class mix; the AI labels may add to it. Open until the human review.
2. Actor profile leftover items (7): a miss scores exactly 0.0667, and the G1058 item scores 1.0 for every model shown. Track B should check these before acceptance.
3. Groups no model can name: 9 frozen Attribution items also concern G1056, G1058 or G1050. The tables leave out the 20 new items; a 29-item variant is in `results.json`.
4. GLM-5.3-Flash, Qwen3.8-27B, MiST and Llama-Primus have many parse failures or truncations on new and frozen items alike.

No SFT-v3 candidate (MT-v2 + SFT-v3, MT-v2 + K + SFT-v3, and the split and v4 runs) is registered or scored; they wait for the dev-based choice in `docs/decisions.md`.

## Re-gate against SFT v4 and v5 (Dec 11)

The 509 gated new items of build `rv_abd_20261210e` were checked with the gate's subject and text
checks against SFT Stage 2 v4, v5 (main and CC BY-SA files) and the v5 variant without the RMS
rewrite rows (`sft_train_norms.jsonl`). The earlier 30 sets were not repeated. No item was dropped.

| Task | Checked | Fail | Minor text overlap only |
|---|---:|---:|---:|
| CVE→Technique | 107 | 0 | 2 |
| CVE→Primary impact | 107 | 0 | 1 |
| CVE→Secondary impact | 15 | 0 | 0 |
| Attribution | 51 | 2 | 0 |
| Actor profile | 162 | 1 | 4 |
| Sigma rule writing | 67 | 0 | 16 |

- Fail (subject): the software name HttpTroy in one teacher reasoning row of v4 (also in v5 and the
  variant), which lists it among Kimsuky tools. It fails 2 Attribution items and 1 Actor profile item.
  They are dropped in build `rv_v2p_20261211a` ("Final plan (Dec 11)").
- Minor: under 0.2 13-gram containment, so the items pass. Only 3 CVE items touch a new v5 family
  (CISA ICS multiple-choice rows).
- 27 Attribution and Actor profile items also have bare post-cutoff IDs in ID-guess lists: reported,
  not counted.
- Flag list: `outputs/benchmark_scaleup/phase2/regate_v5/20261211T044413Z/flags.jsonl` (`NOTE.md`
  beside it). Code: `scripts/benchmark_scaleup_regate.py`.

## Open work

- Done Dec 11: the 11 pending Sigma rule writing items were reviewed (AI-assisted, approved by the user) and build `rv_v2p_20261211b` replaces `rv_v2p_20261211a` (see "Build after the Sigma review (Dec 11)").
- Optional: the 1 hour Attribution and Actor profile spot check (`track_B/review/spot10_v1/`).
- No CVE growth until CTID publishes a new KEV mapping release (`mappings/kev` in Mappings Explorer).
- Frozen test files, `data/manifests` pins and `RISys-Lab/CyberCTI-Benchmarks` are unchanged; nothing was pushed.

## Reduced review (Dec 11)

Superseded by "Final plan (Dec 11)" below: no sheet of this section is to be filled, and the old Track A sheet (`track_A/review/new_kev_ai_human_verified/`) is unusable because its evidence columns are blank.

User decision of Dec 11: cut the human review. Code: `src/cybercti/benchlabel/reduced.py`, `scripts/bsu2_reduced_review.py`, tests `tests/test_benchlabel_reduced.py`. No API calls.

**State: dry run only.** The final sheets are not exported yet; they wait for the flag list of the re-gate against the SFT v4 and v5 data. The rules as written give about 23 hours, not the 8 to 10 hours aimed for. Two smaller variants were counted (below); which rule is used is not decided.

### What goes on the sheets

Seed 20261211, drawn once and saved in `phase2/review_reduced/selection_rules_v1.json`. Samples are drawn from non-anchor rows without looking at the re-gate flags. The blind anchor sheets are the existing ones (the export compares them cell by cell). An anchor that a rule also selects stays on the blind sheet only. Every re-gate flagged item is added and carries a prefilled `regate_flag` column (`rule:set:family`).

| Tasks | On the sheet, besides the anchors | Everything else |
|---|---|---|
| CVE→Technique, CVE→Primary impact, CVE→Secondary impact | every item without a unanimous vote (2 of 3, or no majority); 30 random unanimous items per task (CVE→Secondary impact has only 2) | accepted without review |
| Attribution, Actor profile | known limits (the Attribution items of G1056, G1058 and G1050; the leftover dossiers); 30 random items per task (Attribution has only 15 left, so all) | accepted on the ATT&CK source label |
| Sigma rule writing | the 2 of 3 items; the items whose gold rule matched normal events | accepted (unanimous AI vote, or source label for the 6 source items) |

The Sigma votes are 58 unanimous and 3 two of three, as the track report says. 1 of the 3 and 3 of the 6 normal-event items are anchors, so they are judged blind; the reviewer should look at the broad-rule question after the anchor sheet is filled.

### Sheets (planned paths, under `phase2/`)

Counts without re-gate flags. Minutes: 6 per distinct CVE, 3 per Attribution or Actor profile row, 8 to 10 per Sigma row. These are estimates, not measurements. Fill the reduced sheets or the full ones, not both.

| Sheet | Review + anchor rows | By reason | Hours |
|---|---:|---|---:|
| `track_A/review/new_kev_ai_human_verified_reduced_v1/review_A.xlsx` | 150 + 65 (110 CVEs) | anchor 65, two_of_three 72, no_majority 16, random_unanimous 62 | 11.0 |
| `track_B/review/scale_reduced_v1/review_B_t15.xlsx` | 21 + 30 | anchor 30, known_limit 6, spot_check 15 | 2.6 |
| `track_B/review/scale_reduced_v1/review_B_t18.xlsx` | 9 + 30 | anchor 30, spot_check 9 | 2.0 |
| `track_B/review/t18_ext_reduced_v1/review_B_t18.xlsx` | 19 + 19 | anchor 19, spot_check 19 | 1.9 |
| `track_B/review/t18_new_evidence_reduced_v1/review_B_t18.xlsx` | 8 + 3 | anchor 3, known_limit 6, spot_check 2 | 0.6 |
| `track_D/review/full3_reduced_v1/review_D.xlsx` | 5 + 30 | anchor 30, two_of_three 2, normal_event_match 3 | 4.7 to 5.8 |
| Total | 389 rows | | 22.6 to 23.8 |

There is no reduced pilot sheet for Track B: its items are all in `scale`.

**Do not review from the old Track A sheet** (`track_A/review/new_kev_ai_human_verified/`): its evidence columns are blank, because the exporter dropped evidence given as a string. The exporter is fixed, so the reduced sheet shows the quotes.

Reviewers: on CVE rows, `correct` takes a technique ID or `none` (`none` drops the item); a row without a majority takes `correct` or `reject`, never `accept`.

### Variants counted, not chosen (`phase2/review_reduced/variants_v1.json`)

| Rule | Hours | Track A items left unreviewed | 95% upper bound on the unanimous error rate if the sample has 0 errors |
|---|---:|---:|---|
| as above | 22.7 to 23.8 | 30 of 229 (13%) | 9.5% per task (n=30), 4.9% pooled |
| V1: 10 anchors per task | 17.8 to 18.4 | 57 of 229 (25%) | 9.5% per task, 4.9% pooled |
| V2: V1 and 15 random unanimous per CVE task | 17.0 to 17.6 | 87 of 229 (38%) | 18.1% per task (n=15), 9.5% pooled |

In the variants an anchor that is not drawn follows its track's normal rule. The bounds are one-sided binomial, per CVE→Technique and CVE→Primary impact; they do not account for the small size of the unreviewed pool. No variant reaches 10 hours: the items without a unanimous vote alone cover most CVEs.

All three are selectable and dry-run: rules as written `selection_rules_v1.json` (sheets in `dryrun_2/`), V1 `selection_V1_v1.json` with `--anchor-cap 10` (`dryrun_V1/`), V2 `selection_V2_v1.json` with `--anchor-cap 10 --unanimous 15` (`dryrun_V2/`), all under `phase2/review_reduced/`. The final export takes the chosen selection file and its options; the dry-run folders are not review sheets. The Sigma rule stays as written (no extra unanimous spot check).

### After the review

1. Export the final sheets (once, in an srun on prod with `PYTHONPATH=src:outputs/benchmark_scaleup/pylib`):
   `python scripts/bsu2_reduced_review.py export --final --selection <phase2>/review_reduced/selection_rules_v1.json --flags <flags.jsonl>`
   It writes the sheets, a `review_rows.jsonl` and `summary.json` per folder, and `<phase2>/export_summary_reduced_v1.json`. If it fails partway, run it again with a new `--suffix` (for example `_reduced_v2`); nothing is overwritten.
2. Import each filled workbook with the kit, into its own folder:
   `python -m cybercti.benchlabel import --filled <folder>/<filled>.xlsx --rows <folder>/review_rows.jsonl --out <folder>`
3. Assign and assemble:
   `python scripts/bsu2_reduced_review.py assign --export-summary <phase2>/export_summary_reduced_v1.json --imports <import folders> --out <new folder> --trim --build-id <new id>`
   This applies the Track B anchor conversion and the Track D yes or no conversion itself, so those two steps are not run by hand. It refuses import errors, and a sheet row without a decision (`--allow-incomplete` drops such rows).
4. If a person labelled a CVE row without a majority, step 3 writes `to_gate.jsonl` and stops: those rows have no item and have not passed the full gate or the re-gate. Run `scripts/benchmark_scaleup_gate.py --items <to_gate.jsonl> --track A --rule strict --out <new dir>` against an index that holds the v4 and v5 sets, then repeat step 3 with `--gate-result <new dir>/gate_result.jsonl` and a new `--out`.

Every new item ends in exactly one place (`assignment.jsonl`):

- **Reviewed:** a human decision, original subset name.
- **Accepted without review:** subset `new_kev_ai_unanimous_unreviewed` (CVE tasks), `<subset>_unreviewed` (Attribution, Actor profile, Sigma source items) or `<subset>_unanimous_unreviewed` (AI-translated Sigma items). `meta.extra.review_status` is `accepted_without_review`, `human_review` stays `pending`.
- **Dropped:** rejected, corrected to `none`, no majority and no human label, failed gate, a CVE→Secondary impact item whose CVE→Primary impact label changed or left (its prompt shows that label), or trimmed.

Prompts and labels are otherwise unchanged; frozen items are only copied. A renamed item keeps its old name in `meta.extra.subset_before_review`; a reading by original subset (for example without `new_attack_t18_recut8`) must use both fields. A corrected CVE item loses its AI `valid_techniques` (kept as `ai_valid_techniques`).

**Subset cards.** Both CVE cards state the held-out CTID agreement (26 of 68, 38%) and the T1190 gap: T1190 is the label of 57 of 107 new CVE→Technique items (53%, AI majority before review) against 28 of 118 frozen ones (24%). The unreviewed card says that no person decided its labels. `new_kev_ai_human_verified` is no longer a random part of the new items: it holds the disagreements, a sample and the anchors, so read it together with the unreviewed subset.

**Trim.** `--trim` keeps the first 82 CVE→Technique and 83 CVE→Primary impact survivors, reviewed or not, in the seeded labelling order, after rejections. CVE→Secondary impact is not trimmed. With no rejections about 20 reviewed items per task are trimmed. The error rate of the random sample counts every judged item, trimmed or not (`assign_summary.json`).

**Scores** are reported with and without the unreviewed subsets (every such subset name ends in `_unreviewed`).

## Final plan (Dec 11)

Decisions of the user and the coordinator, applied in build `rv_v2p_20261211a` (1,116 items). Code: `scripts/bsu2_build_v2p.py`, tests `tests/test_bsu2_build_v2p.py`. CPU only; no GPU, no API calls. Output paths below are under `phase2/`.

### Decisions

1. **CVE tasks (option c).** The frozen items are the only CTID-labelled CVE items. The AI-labelled KEV items are the subset `new_kev_ai_experimental`: reported apart, never in a CVE task mean or a suite mean. The CVE rows without a majority label (7 CVE→Technique, 6 CVE→Primary impact, 3 CVE→Secondary impact) have no gold and are left out. No seeded trim. No CVE review.
   - Subset card: the judges' CVE→Technique majority was in the CTID set for 26 of 68 held-out CVEs (38%). The constant answer T1068 gets 19 of 68 there. For CVE→Primary impact the constant T1059 gets 30 of 67, above the judge majority's 25. T1190 is the label of 53% of the subset's CVE→Technique items against 24% of the frozen ones.
2. **Attribution and Actor profile.** The 210 items accepted on ATT&CK source labels (`track_B/srcgt_v1/`): 49 and 161. The 3 HttpTroy re-gate fails are dropped. Known limits: `track_B/known_limits.jsonl` and `track_B/srcgt_v1/known_limits_new.jsonl`.
3. **Sigma rule writing (decision A).** The 6 source-labelled new items stay. Of the 61 AI-translated items, the 50 accepts of the behavioural check without a normal-event match are `new_ai_translated_behaviour_checked`, inside the task mean and reported with and without. The other 11 (6 `translator_failed`, 5 accepts whose gold rule matched normal events) are `new_ai_translated_pending_review`, outside the task mean until a person decides.
   - Subset card: the median accepted gold rule matches 1 event; 334 of 377 value removals and 60 of 92 field removals leave the matched events unchanged; 20 of 55 accepts have the same conditions as the second translation.
4. Frozen items, KQL→Technique and the CAPEC family are unchanged.

### Items per task

| Task | Frozen | New, in the task mean | Experimental or pending | Task mean items | Label source of the new items |
|---|---:|---:|---:|---:|---|
| CVE→Technique | 118 | 0 | 107 experimental | 118 | AI majority, no person |
| CVE→Primary impact | 117 | 0 | 107 experimental | 117 | AI majority, no person |
| CVE→Secondary impact | 44 | 0 | 15 experimental | 44 | AI majority, no person |
| Attribution | 258 | 49 | 0 | 307 | ATT&CK source |
| Actor profile | 20 | 161 | 0 | 181 | ATT&CK source |
| Sigma rule writing | 53 | 56 (6 source, 50 behaviour-checked) | 11 pending | 109 | pipeline source, or AI translation with a behavioural check |
| KQL→Technique | 300 scored (576 in the v1 file, capped by the test19 rule) | 0 | 0 | 300 | |
| CAPEC example→Pattern, CAPEC→CWE | 39, 31 | 0 | 0 | 70 as one family | |

The build holds the six tasks with new items. The manifest records per-subset counts, which subsets are in task means (`task_means`) and the subset cards. All 610 frozen lines are byte-identical to those of `rv_abd_20261210e`, and the 506 carried new items keep their ID, prompt and answer. Inputs and check: `build_inputs/rv_v2p_20261211a/`.

### Required human review

| Track | Required | Optional | Where |
|---|---|---|---|
| CVE tasks | 0 h | | |
| Attribution, Actor profile | 0 h | spot check of 20 items, 1 h | `track_B/review/spot10_v1/` |
| Sigma rule writing | 11 items, 1.5 to 1.8 h (estimate) | | `track_D/review/pending11_v1/` (xlsx, csv, README) |

6 of the 11 Sigma items were blind anchors on `full3`; on the new sheet they show the votes like the other 5. No other earlier sheet needs to be filled. The sheet was tried with a filled copy under `track_D/review_scratch/`: 11 decisions, 0 errors (test decisions, not a review).

### Main score table

Task means in points, no new generation (every item had its saved reply for all 30 models). The frozen-item statistics equal those of the Dec 10 and Dec 11 score folders of `rv_abd_20261210e` in all 192 comparisons. Full table with intervals, report variants, all 30 models and reply counts: `reeval/scores/table_rv_v2p_20261211a.md`. Variants: `reeval/variants/rv_v2p_20261211a.txt`. In `results.md` and `results.json` the group `all` includes the experimental and pending items; the task mean is `all|main`.

| Task (n) | Gemma base | MT-v1 | MT-v2 | MT-v1 + SFT-v2 | + RL (60 steps) | MT-v2 + SFT-v3 (S2 2 ep) | MT-v2 + SFT-v3 | MT-v2 + K + SFT-v3 | MT-v2 + SFT-v3 (Baseten traces) | gpt-oss-120b | Nemotron-3.5-Super | DeepSeek-V4.1-Flash | GLM-5.3-Flash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CVE→Technique (118) | 48.2 | 37.4 | 39.1 | 45.6 | 48.0 | 44.7 | 47.4 | 44.8 | 49.9 | 44.9 | 49.5 | 45.0 | 37.7 |
| CVE→Primary impact (117) | 30.9 | 23.5 | 28.2 | 32.8 | 28.5 | 34.1 | 31.5 | 30.1 | 30.3 | 18.6 | 33.9 | 36.5 | 17.8 |
| CVE→Secondary impact (44) | 18.2 | 10.9 | 11.4 | 20.2 | 17.0 | 11.6 | 15.7 | 9.5 | 16.6 | 5.9 | 8.9 | 16.6 | 5.2 |
| Attribution (307) | 12.2 | 8.6 | 6.3 | 10.1 | 11.2 | 12.4 | 11.8 | 10.1 | 9.3 | 5.1 | 25.1 | 46.0 | 34.7 |
| Actor profile (181) | 42.6 | 42.2 | 47.2 | 52.5 | 50.0 | 50.1 | 48.3 | 47.6 | 48.5 | 44.7 | 43.4 | 61.2 | 29.3 |
| Sigma rule writing (109) | 44.1 | 13.6 | 0.8 | 43.7 | 46.7 | 40.7 | 46.5 | 38.5 | 39.8 | 27.6 | 32.9 | 39.9 | 42.6 |
| CAPEC family (70) | 13.1 | 14.6 | 15.9 | 12.3 | 11.9 | 12.4 | 12.8 | 13.9 | 13.1 | 18.5 | 17.7 | 40.0 | 25.4 |

- The SFT-v3 candidates are for reporting only and do not select a model. The MT rows have no SFT; their Sigma rule writing scores are format failures.
- DeepSeek-V4.1-Flash leads on Attribution (46.0) and Actor profile (61.2). On the CVE tasks the 95% intervals of the trained Gemma models with SFT overlap that of Gemma base.
- Sigma rule writing without the behaviour-checked items (59): Gemma base 49.6, MT-v1 + SFT-v2 52.5, + RL 54.5, MT-v2 + SFT-v3 52.5, DeepSeek-V4.1-Flash 34.1. The behaviour-checked items alone score lower than the frozen ones for the Gemma models with SFT and for Gemma base, and higher for DeepSeek-V4.1-Flash and gpt-oss-120b.
- The experimental CVE→Technique items score 63.6 to 83.1 for these 13 models against 37.4 to 49.9 on the frozen ones; part of the gap is the T1190 share.
- GLM-5.3-Flash has 356 parse failures and 233 truncations over the 1,116 items.

### After the review

Run in srun on prod from a checkout with this code, with `PYTHONPATH=src:<outputs>/benchmark_scaleup/pylib` and `CYBERCTI_TASKS_CONFIG=$PWD/configs/tasks.yaml`. `P` is the `phase2` folder, `F=$P/track_D/review/pending11_v1`, `ID` a new build ID.

```sh
python -m cybercti.benchlabel import --filled $F/<filled>.xlsx --rows $F/review_rows.jsonl --out $F
python scripts/bsu2_build_v2p.py build --build-id $ID --inputs-dir $P/build_inputs/$ID \
    --variants $P/reeval/variants/$ID.txt --sigma-decisions $F/import_<time>/decisions.jsonl
WT=$PWD bash $P/reeval/rescore.sh $ID
python scripts/bsu2_build_v2p.py table --scores $P/reeval/scores/$ID/<stamp> \
    --capec $P/reeval/scores/frozen_capec/20261211T061405Z \
    --old $P/reeval/scores/rv_abd_20261210e/20261210T155933Z $P/reeval/scores/rv_abd_20261210e/20261211T040756Z \
    --out $P/reeval/scores/table_$ID.md
```

Accepted items move to `new_ai_translated_user_approved_ai_assisted` (inside the task mean; user decision of Dec 11, the subset was first planned as `new_ai_translated_human_verified`), rejected items leave the build, and items without a decision stay pending. No new reply is needed.

## Build after the Sigma review (Dec 11)

The 11 pending Sigma rule writing items were reviewed and all 11 accepted (import `track_D/review/pending11_v1_filled_20261211/import_20261211T110444/`, 0 errors; its README lists the reviewer's caveats per item). User decision on provenance: the 11 items are the subset `new_ai_translated_user_approved_ai_assisted`, counted in the Sigma rule writing task mean. They are not a human-only review. Their subset card (in the build manifest) states:

- the decisions were written with an AI assistant; reviewer field verbatim: "codex assisted (With ASTRA 6.2 XHigh)";
- the user approved them on Dec 11;
- 6 of the 11 were blind anchors on `full3` and were judged here with the AI votes on the sheet (the card names them);
- the reviewer's caveats are in the import folder's README.

Build `rv_v2p_20261211b` (1,116 items, commit `a70d2d4`, clean tree) replaces `rv_v2p_20261211a`. Inputs and check: `build_inputs/rv_v2p_20261211b/`. All 610 frozen lines are byte-identical, the 506 carried new items keep ID, prompt and answer, and the only items not carried from `rv_abd_20261210e` are the 3 HttpTroy re-gate fails. Rescored offline for all 30 models with no missing reply; the frozen-item statistics equal those of `rv_v2p_20261211a` in all 180 comparisons. Table: `reeval/scores/table_rv_v2p_20261211b_v2label.md` (header corrected on Dec 11: nothing pending, the 11 items are user-approved and AI-assisted; the first version `table_rv_v2p_20261211b.md` is kept); scores `reeval/scores/rv_v2p_20261211b/20261211T070935Z/`; variants `reeval/variants/rv_v2p_20261211b.txt`.

### Final items per task

| Task | Task mean items | Of which new | Outside the task mean |
|---|---:|---|---|
| CVE→Technique | 118 | 0 | 107 `new_kev_ai_experimental` |
| CVE→Primary impact | 117 | 0 | 107 `new_kev_ai_experimental` |
| CVE→Secondary impact | 44 | 0 | 15 `new_kev_ai_experimental` |
| Attribution | 307 | 49 (ATT&CK source) | 0 |
| Actor profile | 181 | 161 (ATT&CK source) | 0 |
| Sigma rule writing | 120 | 67 (6 source, 50 behaviour-checked, 11 user-approved AI-assisted) | 0 |
| KQL→Technique | 300 scored (576 in the v1 file, capped by the test19 rule) | 0 | 0 |
| CAPEC family (CAPEC example→Pattern, CAPEC→CWE) | 70 | 0 | 0 |

No item is pending review.

### Sigma rule writing scores (points)

Only Sigma rule writing changed; the other task means equal those of `rv_v2p_20261211a` above.

| Group (n) | Gemma base | MT-v1 + SFT-v2 | + RL (60 steps) | MT-v2 + SFT-v3 (S2 2 ep) | MT-v2 + SFT-v3 | MT-v2 + K + SFT-v3 | MT-v2 + SFT-v3 (Baseten traces) | DeepSeek-V4.1-Flash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Task mean (120) | 42.5 | 43.8 | 47.1 | 41.2 | 45.2 | 39.2 | 40.8 | 39.6 |
| Without behaviour-checked (70) | 46.1 | 51.3 | 54.1 | 46.3 | 49.4 | 42.8 | 49.3 | 34.4 |
| User-approved, AI-assisted alone (11) | 27.3 | 45.0 | 51.7 | 46.3 | 32.6 | 45.2 | 50.7 | 36.4 |

The 120 items are the same items as the Dec 10 build `rv_abd_20261210e` with unchanged labels, so the task means equal the Dec 10 Sigma numbers. The 11-item group has intervals about 55 points wide.

## Benchmark v2 frozen and published (Dec 11)

User approval of Dec 11, relayed by the coordinator (task_c9501fe32f29). v1 is unchanged.

### Which items v2 holds

v2 is the scored test set: the 19 benchmarks of the test19 set plus the new items in task means of build `rv_v2p_20261211b`. A v1 file with more than 300 items is capped at 300 by the test19 rule (the first 300 by sha256("42:<task>:<id>"), in source order). Every earlier score used that rule, and the capped files equal the test19 subset files byte for byte. KQL→Technique is therefore 300 items in v2. The 576 in the Dec 11 report was the full v1 Stage 3 split, which stays on the Hub at `benchmarks/t07_test_c2025-07-01/` as the store of record; it was never the scored set.

| Benchmark | v2 items | v1 file | How |
|---|---:|---:|---|
| CVE→Technique (t01) | 118 | 118 | v1 |
| CVE→Primary impact (t02) | 117 | 117 | v1 |
| CVE→Secondary impact (t03) | 44 | 44 | v1 |
| CVE→CWE (t04) | 300 | 122,254 | capped |
| CVSS v3.1 (t05) | 300 | 117,406 | capped |
| CVSS v4.0 (t06) | 300 | 42,609 | capped |
| KQL→Technique (t07) | 300 | 576 | capped |
| SPL→Technique (t08) | 300 | 443 | capped |
| Atomic→Technique (t09) | 300 | 384 | capped |
| SigmaHQ rule→Technique (t10) | 174 | 174 | v1 |
| SigmaHQ rule→Tactics (t11) | 180 | 180 | v1 |
| Procedure→Technique (t12) | 300 | 2,439 | capped |
| Procedure→Tactics (t13) | 300 | 2,438 | capped |
| Procedure→Mitigations (t14) | 300 | 1,745 | capped |
| Attribution (t15) | 307 | 258 | v1 plus 49 new |
| CAPEC example→Pattern (t16) | 39 | 39 | v1 |
| CAPEC→CWE (t17) | 31 | 31 | v1 |
| Actor profile (t18) | 181 | 20 | v1 plus 161 new |
| Sigma rule writing (t19) | 120 | 53 | v1 plus 67 new |
| **All** | **4,011** | | |

The 229 `new_kev_ai_experimental` items (CVE→Technique 107, CVE→Primary impact 107, CVE→Secondary impact 15) are written apart under `experimental/` and are in no task or suite mean.

v1 items keep their v1 bytes: the assembler's annotation on carried v1 items (benchmark_version, label_source, subset, known_limit) was checked to be the only difference and is not in v2. The 61 known limits are listed in `manifest.json`. New items keep the bytes of the scored build.

### Corrected score table

`reeval/scores/table_rv_v2p_20261211b_v2label.md` (the earlier table is kept). Its header now says that no item is pending review and that the 11 reviewed Sigma items are `new_ai_translated_user_approved_ai_assisted`: the review decisions were written with an AI assistant and approved by the user, not a human-only review. The scores are unchanged. Code: `scripts/bsu2_build_v2p.py` (`table`).

### Leakage check against SFT Stage 2 v5

CPU job 1929832 on prod. Folder `v2_freeze/leakage_20261211T081056Z/` (`summary.json`, `flags.jsonl`). Code: `scripts/benchmark_scaleup_regate.py --profile v2_freeze`. The 277 new items in v2 task means were checked against `cti_traces_v5/sft_train.jsonl` (85,679 rows) and `sft_stage2_cc_by_sa_v5.jsonl` (6,821 rows) with the gate's checks: exact, MinHash, 13-gram, and the subject check on ATT&CK IDs and names (content rule for Attribution and Actor profile, as decided; strict rule for Sigma rule writing).

| Task | Checked | Fail | Minor text overlap | Bare post-cutoff ID (reported, not counted) |
|---|---:|---:|---:|---:|
| Attribution | 49 | 0 | 0 | 6 |
| Actor profile | 161 | 0 | 4 | 21 |
| Sigma rule writing | 67 | 0 | 16 | 0 |

- Minor text overlap, Actor profile (prompt 13-grams, containment 0.018 to 0.023, one t12 train row about Star Blizzard): `v2p-t18_test_G1054_r8d2_seed42`, `v2p-t18_test_G1056_r8d3_seed42`, `v2p-t18_test_G1059_r8d4_seed42`, `v2p-t18_test_S9064_d1_seed42`.
- Minor text overlap, Sigma rule writing (reference rule 13-grams with t19 train rows, containment 0.0005 to 0.056, shared Sigma YAML wording): 16 items, ids in `flags.jsonl`.
- Bare post-cutoff ATT&CK IDs in two training ID lists (t12 train relationship rows): Attribution `G0129_soft_b0..b2`, `G1052_soft_b0..b2`; Actor profile `C0058` to `C0064` dossiers (16 items) and `S1236`, `S1237`, `S1238`, `S1248`, `S1249`. The gate's rule counts a bare ID only when the row also holds the object's name, an alias or an item sentence; none does.
- For information, the strict rule (every key, including answer group IDs and names, as the Phase 1 audit join) flags 49 of 49 Attribution and 117 of 161 Actor profile items, because v5 names the answer groups. The Phase 1 audit found the same for the frozen Attribution and Actor profile tests, which is why the content rule was chosen. Folder `info_gate_B_strict/`.
- Positive control: 5 of 5 frozen CVE→CWE train items that are v5 rows fail. The build was not changed.

### Frozen folder and Hub

- Folder: `$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmark_v2/` with `tasks/`, `experimental/`, `manifest.json` (per-file sha256, v1 source and derivation, label provenance per subset, subset cards, known limits, scoring commit), `README.md` (data card) and `SHA256SUMS`. Freeze commit `58f18eb`, clean tree; scoring commit `a70d2d4`. A first attempt stopped on a check after writing two files; it was moved, not deleted, to `data/processed/superseded/benchmark_v2_incomplete_20261211T0830Z/` with a NOT_A_BENCHMARK.txt.
- Hub: `RISys-Lab/CyberCTI-Benchmarks` revision `fd0f03c2d91c24bdbb1b5d8ea45fd2bb32a89bbb` (parent `6805e32e`), private before and after. 22 configs under `v2/` (`v2_<benchmark>` and `v2_experimental_<task>`), the data card at `v2/README.md`, and a section and configs appended to the root README (old keys and text unchanged). No earlier file changed (blob ids compared). Each config was read back with `load_dataset` at the new revision and matched the local items row by row; each Parquet file matched its sha256. Record: `v2_freeze/hub_staging_20261211/publish_record.json`. `data/manifests/datasets.yaml` has 22 new `v2_*` entries; no earlier entry changed.
- Code: `scripts/bsu2_freeze_v2.py` (`freeze`, `publish`), tests `tests/test_bsu2_freeze_v2.py`.
- Superseded on Dec 12 by the re-freeze in `data/processed/benchmark_v2_20261212/` (Hub revision `e092321e`), which changed only the label_source and human_review of the 11 AI-assisted Sigma items; see "Benchmark v2 re-frozen (Dec 12)". This folder and revision `fd0f03c2` are kept.

## Fixes after the PR #11 review (Dec 12)

The frozen v2 files and the Hub copy were not changed by these fixes. The code changes below affect later builds, freezes and score tables. The label fix was then applied by a re-freeze; see "Benchmark v2 re-frozen (Dec 12)".

- Leakage. The gate's best-row 13-gram containment was a lower bound for training files. The gate now rechecks every row for a hit under the floor, and a rescan of the 277 new v2 items found none at 0.2 or more (highest 0.1596). Details: `benchmark_scaleup_phase2_gate.md`, section "Best-row containment recheck (Dec 12)".
- Score groups. `scripts/bsu_reeval.py` adds a `task_mean` group: items whose `meta.extra.in_task_mean` is not false and whose subset the build manifest does not list in `subsets_out_of_task_means`. `compare` and `table` default to it. A results.json written before this change falls back to the `main` variant, and to "all" only when the task has no subset outside the means; on the `rv_v2p_20261211b` scores this gives CVE→Technique n 118. The "all" group is kept and printed as including experimental and pending items (n 225 for CVE→Technique). `score --known-limits` takes a JSONL of {item_id, known_limit} or a v2 manifest.json, and by default reads the known_limits map of the scored folder's manifest when it has one, since the v1 items of the frozen v2 keep their v1 bytes and carry their known limits only in the manifest.
- Freeze. `scripts/bsu2_freeze_v2.py` puts a new item in `tasks/` or `experimental/` by its `in_task_mean` field, refuses a new item without it, and refuses a disagreement with the build manifest. The old code split by the subset name `new_kev_ai_experimental` only, so a pending Sigma item would have entered a task file. The manifest now takes `subsets_out_of_task_means` from the items, takes the scoring commit from the score folder, and records the sha256 of the test19 manifest, the results.json and the score table. A test runs `freeze()` on a small fixture.
- Label source of the 11 Sigma rule writing items. They were labelled `ai_majority_human_verified` with human_review `accepted`, which reads as a human-only review. A later build gives them label_source `ai_translated_user_approved_ai_assisted` and human_review `user_approved_ai_assisted` (decision rows may now name both; `cybercti.benchlabel.assemble`). The frozen v2 still holds the old values in `tasks/t19_test.jsonl`; the subset name and card already state that the review was AI-assisted and approved by the user. Changing the frozen values needs a re-freeze and a Hub update, which change the file's sha256, the manifest, `SHA256SUMS` and the Hub revision. The user approved the re-freeze on Dec 12 (section below).
- KQL→Technique counts 300 scored items in the tables above (576 is the v1 file). The data card now says the gate ran against the training sets of every CyberCTI-trained model.

## Benchmark v2 re-frozen (Dec 12)

User approval of Dec 12, relayed by the coordinator. The re-freeze applies the label fix of PR #11 review finding 6 to the frozen files and the Hub copy. Change from revision `fd0f03c2` to `e092321e`: only `meta.extra.label_source` (`ai_majority_human_verified` to `ai_translated_user_approved_ai_assisted`) and `meta.extra.human_review` (`accepted` to `user_approved_ai_assisted`) of the 11 Sigma rule writing items of `new_ai_translated_user_approved_ai_assisted`. Nothing else in any item changed.

- Build `rv_v2p_20261212a` (commit `366c6c1`, clean tree) from the same inputs and review decisions as `rv_v2p_20261211b`: the prepared item files are byte-identical, the CVE, Attribution and Actor profile files are byte-identical, and in Sigma rule writing exactly 11 of 120 lines differ, in those two fields only.
- Frozen folder `$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmark_v2_20261212/` (freeze commit `aef4785`, clean tree). Against `data/processed/benchmark_v2/`: 21 of 22 JSONL files are byte-identical; `tasks/t19_test.jsonl` has the same 120 ids in the same order, and 11 lines differ in the two fields only (ids, task, split, prompt, answer, subset and in_task_mean equal). Totals stay 4,011 items plus 229 experimental. The manifest differs only in freeze and build provenance (build id, commits, time, derivation text), the t19 sha256, the scoring fields (score folder, its sha256 and the table) and a new `supersedes` record; rows, per-subset counts, subset cards and known limits are equal. The data card has a "Changes" section and the wording fixes of the PR #11 review.
- Scoring. The scorer and the task-mean code do not read label_source; `bsu_reeval.py` uses it only for the report groups `label:*` (both values are `ai_labelled`) and `label_source:*`. Rescored offline from a clean tree (`reeval/scores/rv_v2p_20261212a/20261212T074903Z/`, commit `aef4785`): against the `rv_v2p_20261211b` scores, 2,400 shared group statistics of the 30 models are equal, every item score is equal, and the new `task_mean` group equals the old task mean in all 180 model and task pairs. The only group that changed name is `label_source:` of t19. Table: `reeval/scores/table_rv_v2p_20261212a_clean.md`.
- Hub: `RISys-Lab/CyberCTI-Benchmarks` revision `e092321e2dfb4e9f00cfc14cff48e8962aa8c7e6` (parent `fd0f03c2`), private before and after. One commit replaced `v2/tasks/t19_test/test.parquet`, `v2/README.md`, `v2/manifest.json` and `v2/SHA256SUMS`; no file was added or removed and no other blob changed. All 22 configs were read back row by row and matched. `fd0f03c2` stays in the history. Record: `v2_freeze/refreeze_20261212/hub_staging_20261212/update_record.json`; comparisons in `v2_freeze/refreeze_20261212/`.
- `data/manifests/datasets.yaml`: the 22 `v2_*` entries point at `e092321e` and the new folder; `v2_t19_test` has the new sha256, Parquet sha256, commit and date.
- A first re-freeze recorded a score folder written while the checkout had uncommitted edits to the freeze script (scoring commit flagged dirty). It was moved, not deleted, to `data/processed/superseded/benchmark_v2_20261212_scoring_dirty/` with a NOT_A_BENCHMARK.txt; its items equal those of the re-freeze.
- Code: `scripts/bsu2_freeze_v2.py` (`freeze --build-id --scores --table --supersedes`, `update`), tests `tests/test_bsu2_freeze_v2.py`.
