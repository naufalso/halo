# Benchmark test coverage scale-up: Phase 1 audit (Dec 10 2026)

Phase 1 of `docs/stages/benchmark_scaleup_brief.md`: an audit with no API spend for every track. Five track workers and one inventory worker ran in parallel. Each wrote a detailed report, and this file combines them.

| Track | Tasks | Detailed report |
|---|---|---|
| A | t01, t02, t03 | `docs/stages/benchmark_scaleup_audit_track_A.md` |
| B | t15, t18 | `docs/stages/benchmark_scaleup_audit_track_B.md` |
| C | t16, t17 | `docs/stages/benchmark_scaleup_audit_track_C.md` |
| D | t19 | `docs/stages/benchmark_scaleup_audit_track_D.md` |
| E | t07, t08, t09 | `docs/stages/benchmark_scaleup_audit_track_E.md` |
| Subject check inventory | all | `docs/stages/benchmark_scaleup_audit_subject_inventory.md` |

Raw counts, candidate lists, scripts and logs are under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/` (not in git). No API that costs money was called, no item was labelled, and no frozen file, manifest pin or Hub repo changed. All Python ran on `prod` through srun or sbatch.

## Summary

| Track | Recommendation | Realistic new test items after the subject check | Two-judge API cost (scale, scenario M to H) | Human hours (scale) |
|---|---|---|---|---|
| A (t01 to t03) | Go for t01 and t02. t03 is conditional on the pilot. | t01 280 to 300, t02 250 to 265, t03 110 to 115, from 323 post-cutoff KEV CVEs | 8 to 68 USD | about 33, plus about 7.5 for the anchor samples |
| B (t15, t18) | Go for ATT&CK-derived items under the content-level subject rule. No-go for advisory-derived items. | t15 +62 to +108 (320 to 366 in total), t18 +40 to +51 (60 to 71 in total) | 0 needed. The optional leak-check judge costs 3 to 11 USD. | 5 to 8 |
| C (t16, t17) | No-go for growth. Report a CAPEC family score with a cluster bootstrap. | 0 | 0 | 0 |
| D (t19) | Go, small. | +19 to +26 (72 to 79 in total, 89 at most) | 2 to 8 USD | 3.5 to 4 |
| E (t07 to t09) | Low priority. t07 growth is optional; t08 and t09 are no-go. | t07 +250 to +320. t08 and t09 under 30 each. | 5 to 16 USD for t07 | about 13 for t07 |

At the scale of every recommended track, Track E included, the total is about 19 to 30 USD in scenario M and about 62 to 103 USD in scenario H; the split per provider is in "Cost basis". Human review takes about 50 hours without Track E and about 65 hours with it, mostly for Track A.

The pilots (about 50 items per track; Track D's 26 items are both its pilot and its scale) cost about 4 to 5 USD in M and about 15 to 18 USD in H. Track A's proposed blind run on the 118 CTID-labelled t01 test CVEs adds about 3 to 7 USD in M and 10 to 25 USD in H.

Only t01, t02 and t15 can reach the 300-item target, and only when the new items are pooled with the frozen ones. New t01 items alone come to 280 to 300; t01 is 398 to 418 with the 118 frozen items, and t02 is 367 to 382. t03 can be scored on its own (more than 100 items). t18 and t19 stay below 100 and are reported inside their families. t16 and t17 cannot grow under the cutoff rule.

## How the subject check was run

The inventory worker indexed 25 sets: every training set named in the brief, including the Stage 1 v3, Stage 2 v3 and CC-BY-SA builds that were finished on the morning of Dec 10. It also indexed the frozen Stage 3 splits and RedSage-Conv as separate columns. For each set it recorded CVE, GHSA, CISA advisory, ATT&CK G/C/S, CAPEC and UUID keys, and hits of a names dictionary. The dictionary holds 3,345 names and aliases from ATT&CK 20.1 and the MISP threat-actor cluster.

One join (`subject_check.py`, srun on `prod`, 8 CPUs) ran over all 26,758 candidate rows from the five tracks. Output: `audit/join_final/out/` (`summary.md`, `per_candidate.jsonl`); the breakdowns are in `audit/join_final/logs/breakdown.out`. A candidate survives when none of its keys or non-ambiguous names appears in any training set or web seed set. The join treats the frozen Stage 3 train and dev split as its own column, not as a training set, so its `survivor_and_not_in_train_dev` column is the conservative count. The track reports were written before the inventory was ready and say "pending" for the subject check; the counts below replace those entries.

| Track and source | Candidates | Survive the join | What removes the rest |
|---|---:|---:|---|
| A, KEV CVEs published on or after 2025-07-01 (per task) | 324 | 323, or 319 if Stage 3 train and dev rows count as training | CVE-2025-59287 is in one RLVR v2 prompt (it came from a frozen train item that cites it). 5 CVEs in all (that one included) are named in Stage 3 train or dev rows of other subjects. The ceilings do not move. |
| A, KEV CVEs added after the cutoff but published earlier | 89 | 28 (all are train or dev subjects, so all are dropped anyway) | train and dev subjects may never move to test |
| A, NVD tier 3, not in KEV (per task) | 7,713 | 7,713 | none |
| B, ATT&CK items, the frozen t15 and t18 tests included | 437 | 0 | group names, aliases and IDs are in every training set |
| B, CISA advisories (t15 / t18) | 19 / 18 | 6 / 6 | advisory IDs and actor names in mid-training v2 seeds and SFT |
| C, all CAPEC units, the frozen t16 and t17 tests included | 475 | 0 | the pattern ID or name is in SFT v2 and Stage 2 rows for all 475, and in mid-training or Stage 1 for 243. For CAPEC-9, 3 sampled SFT v2 rows (of 9) hold it only in the assistant reasoning of t16 train items, where the teacher lists candidate patterns; the other patterns were not checked by field. |
| D, Splunk detections | 458 | 456 | 2 macOS detections whose names are generic phrases ("macos gatekeeper bypass"); both are t08 test items, not t19 candidates that can be built |
| D, Atomic Red Team tests | 384 | 384 | none, but no item can be built without logs |
| E, all sources | 586 | 585 | 1 Azure hunting query ID |

The join reads subject keys only. Two tracks need more than that:

- **Track B.** The join's content-only column counts the answer group's ATT&CK ID as content, and every group ID is in training, so the column is about zero by construction. Track B ran its own content-level scan: the item's own post-cutoff sentences, campaign names created after the cutoff, and advisory IDs, over about 3.6 million rows. The sentence matcher found 97.8% of known pre-cutoff sentences. Under that reading 256 of 258 frozen t15 items, 18 of 20 frozen t18 items, and almost all new ATT&CK items survive. The Track B counts in this report use that reading. The strict column of the join agrees with Track B's strict count for group items (0). For the 8 campaign dossiers the join gives 0 and Track B gives 5: the bare campaign IDs (C0058 to C0064) hit rows of model reasoning that list IDs one after another, which Track B treats as false positives.
- **Track E.** Rule names are not keys, so Track E candidates pass the join by construction. Text decontamination (13-gram, MinHash, exact) against the training sets decides for them and is a Phase 2 step.

## Did the web collection and the ATT&CK-derived rows exclude post-cutoff material?

**Web collection.** It removed everything it could date, and nothing dated on or after 2025-07-01 is in any web or mid-training seed file. The collector dropped 895 URLs for a post-cutoff URL date and 508 pages for a date, a later year, or a post-cutoff CVE or ATT&CK ID in the text (`scripts/scaleup_web_collect.py` lines 1094-1095, 1188-1220 and 1421-1428). Two gaps remain:

- 4,063 of 9,918 web seeds (41%) are undated. They were kept because their search was bounded by the cutoff date (lines 1415-1420), which does not prove they are older.
- One CVE that NVD rejected (CVE-2023-44354, `published` 2026-11-05) passed the CVE check, because rejected records are not loaded and the check then falls back to the year in the ID. It is in 1 web seed row and 1 row each of `v2d` and `v2d_g30`.

The filter checks IDs, not names. 117 seed rows name a group, 42 a campaign and 485 a software that ATT&CK added after the cutoff. Most of these are names that already existed before the cutoff (for example RedLine Stealer or Qilin), so this does not show post-cutoff text.

**ATT&CK-derived rows.** Partly. Objects and relationships created on or after the cutoff were dropped as catalog records: 37 techniques, 79 software, 1 tactic and 86 mitigation links in the v1 seed report. Post-cutoff material still entered in two ways:

- **IDs.** 276 of the pre-cutoff `uses` relationships point at a technique created after the cutoff (T1685 112 times, T1685.005, T1680, T1686 and others), and current Sentinel rules carry current tags. Rows with a post-cutoff technique or tactic ID: 3,469 in mid-training v1 (the corpus behind RISTA) and 5,437 in `v2d_g30`. The v1 tactic leak was already recorded in `docs/stages/rista_reproduce.md` (lines 411-416). The frozen t03 test has 3 items whose gold is T1685, so the scored models may have seen that ID in mid-training.
- **Text.** Mid-training seeds were written from ATT&CK 20.1 text. 145 of 668 technique descriptions and 91 of 386 group procedure bundles differ from 17.1; the changes were not read for new facts.

Group and campaign descriptions (the t15 and t18 subjects) were excluded from the mid-training seeds. No 20.1 description was found verbatim in mid-training, SFT v2, Stage 1, Stage 2, RLVR or the web seeds. Group names and pre-cutoff procedure sentences are in training by design.

**CVEs.** Post-cutoff CVEs are almost absent from training: 0 rows in mid-training v1 and at most 6 rows in any set. Most of these are in assistant reasoning (teacher traces), not in prompts.

## Track A: t01, t02, t03 (CVE to ATT&CK, CTID method)

- **CTID has no new mappings.** The Mappings Explorer and attack_to_cve upstream heads equal our pins. The last KEV mapping release is kev-07.28.2025, which the frozen test already uses. So there are no new labels from the source itself, and all new gold must be an AI draft verified by a person.
- **The real supply is 324 KEV CVEs published on or after 2025-07-01** that NVD accepts as items. 323 survive the subject check. KEV adds about 25 to 30 such CVEs a month.
- **Expected items per task.** CTID base rates give about 313 t01, 278 t02 and 122 t03 items before rejections. t03 needs a secondary impact, which CTID gives for only 38% of CVEs.
- **KEV entries added after the cutoff for older CVEs are not a source.** There are 91 of them, all t04 to t06 train or dev subjects, and 53 are named in SFT Stage 1 v3a.
- **Format and scorer fit as they are.** The prompt, answer and technique rule stay the same; a new gold loader and label provenance are needed.
- **New items are a different population.** The current test holds CTID-labelled CVEs of any age, dated by the CTID release. The new items are post-cutoff CVEs with AI-drafted gold, so the benchmark version must report them as a separate subset.
- **Going past 300.** That needs the 7,713 NVD tier 3 CVEs outside KEV (all survive the subject check). They are not known to be exploited, and three CNAs hold 92% of them (VulDB, GitHub, VulnCheck). They need a cap per CNA and their own subset.
- **Label effort.** About 1.9, 3.1 and 4.6 minutes per item for t01, t02 and t03, assuming 70%, 55% and 35% of items are `ai_agree`. About 6.2 minutes per CVE for all three tasks, or about 33 hours for the 324 CVEs. These shares are estimates from label entropy in CTID data, not measurements.
- **Free pilot check.** Run the AI draft blind on the 118 CTID-labelled t01 test CVEs and measure agreement with CTID's analysts. The judges may have memorised public CTID labels, so this gives an upper bound.
- **Risks.** ATT&CK version drift: 3 IDs of the 16.1 mapping are revoked in 20.1, and the scorer does not remap revoked IDs, so judges must answer in 20.1 IDs through the resolver. Some labels need evidence from vendor advisories, which cannot go into the item. AI-drafted labels may differ from CTID's analysts.
- **Recommendation.** Go for t01 and t02 on the 324 KEV CVEs. Go for t03 only if the pilot's disagreement on t03 stays under about 60%; otherwise report t03 inside the t01 to t03 family.

## Track B: t15 attribution, t18 cited actor profile

- **The frozen tests already use the post-cutoff ATT&CK material.** Rebuilding from ATT&CK 20.1 reproduces all 258 t15 and 20 t18 test items exactly. Refreshing ATT&CK adds nothing.
- **ATT&CK growth with the existing format is small.** For t15 it is 9 items. For t18 it is 32 dossiers from relationships the frozen dossiers did not sample, plus 4 at a threshold of 2.
- **Growth with new item kinds is larger.**
  - t15 bundles of post-cutoff software procedure sentences, with software names masked too. There are 107 such bundles, or 61 when they are rebuilt from the 33 software that ATT&CK created after the cutoff and whose names are not in training.
  - t18 campaign dossiers with a "Target campaign" prompt: 5 campaigns pass, giving 5 to 16 dossiers.
- **The labels come from ATT&CK (`source_original`).** A person checks masking and leakage, about 2 to 3 minutes per item, or 5 to 8 hours in total. No AI label is needed.
- **Advisories: no-go.**
  - 19 CISA advisories fall after the cutoff. 6 are US government work alone (`us_gov`), and none of those 6 is about an ATT&CK group.
  - 50 FBI IC3 advisories are listed after the cutoff, but their authorship cannot be judged without the PDFs, and their three ATT&CK actors are already t15 and t18 test subjects.
  - The NSA listing returned HTTP 403.
  - Actors outside ATT&CK would need a new task variant.
- **The subject rule decides this track.** The strict rule drops an item whose actor name or alias appears in any training set. It leaves no item whose answer is an ATT&CK group, and the 258 frozen t15 and 20 frozen t18 items fail it too, because group names appear in every training set, our own Stage 3 train split included. With false ID hits removed (hotel guest numbers such as G1056), only 3 groups survive: TeamPCP, Water Galura and The Gentlemen. No model can name them, so items about them measure guessing. The content-level rule asks whether the model saw this item's post-cutoff evidence, and almost all ATT&CK items pass it.
- **Risks.**
  - Unique malware names leak the answer: 28 frozen t15 items name software that only the answer group uses.
  - A new ATT&CK object can describe old events: campaigns C0057, C0060 and C0061 cover 2022 to 2024 events and are named in training.
  - The new items are concentrated in a few groups, so scores need a cluster bootstrap by group.
- **Recommendation.** Go for ATT&CK-derived growth under the content-level rule, as a new benchmark version. That gives t15 320 to 366 items in total, depending on whether software names count as content, and t18 60 to 71 dossiers (family only). Treat advisory-derived items as no-go.

## Track C: t16, t17 (CAPEC)

- **No growth in the current item type.** The frozen test already holds every example instance of the 58 held-out patterns: 39 t16 items over 29 patterns, and 31 t17 items over 21 patterns. CAPEC 3.9 (2023) is still the latest release, and no pattern carries a date on or after the cutoff.
- **Other fields of the held-out patterns would be new item types**, and they are as old as the training data. The best option is a description-input item: 43 t16 and 35 t17 items after text filters, so 82 and 66 in total, both under 100.
- **Their subjects are in training.** The join finds the pattern ID or name of every CAPEC candidate (the frozen test items included) in SFT v2 and Stage 2 rows, and of 243 in mid-training or Stage 1. For CAPEC-9 the sampled SFT v2 hits are in the teacher's reasoning on t16 train items, where it lists candidate patterns, so this exposure is to the pattern's name and ID, not to the held-out example text. Under a strict reading the frozen t16 and t17 tests fail as well.
- **The interval is limited by the number of patterns, not items.** The cluster bootstrap width at a mean of 0.5 is 0.34 for t16 and 0.39 for t17. A CAPEC family score gives 0.32, and adding description items gives 0.24. Current models score 0.000 to 0.017 on t16, so more t16 items of the same kind would not separate them.
- **Recommendation.** No-go for growth; report a CAPEC family score with a cluster bootstrap over patterns next to the two task scores. If the user waives the cutoff rule for CAPEC, the description items could instead become a t21 test slice, since t21 already asks description questions on train patterns.

## Track D: t19 (Sigma rule writing), audit only

- **459 Splunk detections were created after the cutoff, and 458 have an attack log in the attack_data pin.** Only 59 of them translate to Sigma with the current deterministic translator; 53 of those are the frozen test.
- **The cheapest new items.**
  - 4 items need only a generator change: accept logs whose descriptor labels them as PowerShell or Security but which also hold Sysmon events.
  - 2 items need a download of about 54 MB of logs, which needs approval.
  - About 26 more detections fit the format if an AI translates them, with an assumed 50% to 75% pass rate.
- **Ceiling.** About 72 to 79 items with the format and scorer unchanged, and 89 at most. New Windows log categories reach about 120 items, but need a generator change and about 203 MB of logs. The 271 detections without a Windows log would be a new task.
- **Atomic Red Team adds nothing without a lab.** 384 tests were added after the cutoff; they ship no logs and would need an instrumented Windows lab. All 384 are already t09 test items.
- **Newer upstream commits add 0 items.**
- **Label effort.** Today the pipeline has no human step. An AI-translated rule needs about 8.4 minutes of review per item, about 4 hours in total.
- **Recommendation.** Go, small. t19 stays below 100 items and is reported inside its family.

## Track E: t07, t08, t09 (detection rule to technique), optional

- **These tasks already have 576, 443 and 384 test items**, above the 300 target.
- **t07.** The `Hunting Queries` folders of Azure-Sentinel (MIT, an existing pinned source) are not read by the t07 loader today. They hold 381 unique post-cutoff hunting queries with technique tags, which gives a realistic 250 to 320 items. Other KQL repositories on listed licences add 136 candidates, about 100 usable.
- **t08 and t09.** Other repositories give 28 SPL and 25 procedure candidates. That is no-go.
- **Labels and cost.** The rule's own tag is the label. A two-judge tag check is still advised, because hunting-query tags are broad: about 2 minutes per item for a person, about 13 hours for t07.
- **Licence decisions left to the user.**
  - BSD-3-Clause (16 candidates).
  - GPL-3.0 sources, not counted: anvilogic armory and LOLBAS.
  - A large MIT set that was left out on quality: df00tech, with 890 KQL and 890 SPL rules, apparently written from the technique ID.
- **Download overrun.** The worker downloaded about 54 MB against an approved 50 MB.
- **Recommendation.** Low priority. Build t07 growth only if more t07 items are wanted; treat t08 and t09 as no-go.

## Cost basis

The tracks measured or estimated tokens per item; the estimates use characters divided by 4, because the venv has no tokenizer. Prices are OpenRouter list prices read from the keyless models API on Dec 10 2026 (`audit/prices_20261210/`), in USD per million tokens, input and output. Direct provider prices may differ. The judge models are not chosen yet; that is an open decision.

| Scenario | Judge 1 | Judge 2 | Combined rate for both judges, per million tokens of the two-judge total (input / output) |
|---|---|---|---|
| M | openai/gpt-6.2-sol (2 / 10) | mistralai/mistral-large-4-0 (0.7 / 2.1) | 1.35 / 6.05 |
| H | openai/gpt-6.2-astra (8 / 40) | mistralai/mistral-large-4-0 (0.7 / 2.1) | 4.35 / 21.05 |

| Track | Items judged | Tokens for both judges | M (USD) | H (USD) |
|---|---|---|---|---|
| A, lean context, 324 CVEs | 324 CVE calls (about 713 items) | 5.0M input, 0.26M to 2.2M output | 8 to 20 | 27 to 68 |
| A, each 100 extra NVD tier 3 CVEs | 100 CVE calls | 1.5M input, 0.08M to 0.7M output | 2.6 to 6.2 | 8.4 to 21 |
| B, optional leak check, 159 items | 159 | 0.38M input, 0.41M output | 3 | 11 |
| D, about 26 AI-translated rules (draft on judge 1, then two judges) | 26 | 0.43M input, 0.21M output | 2 | 8 |
| E, t07 Azure hunting | 381 | 0.76M input, 0.61M output | 5 | 16 |
| C | 0 | 0 | 0 | 0 |

Track A's input is about 96% a static prefix (method summary and technique list), so prompt caching would lower the input cost. The richer prompt with the full CTID method roughly doubles Track A's input, adding about 6 USD in M and 19 USD in H. The output range depends on how much reasoning the judges produce. Mistral runs at `--max-rps 4`.

Split per provider at scale (A, B, D and E; each judge sees the same items; Track D's draft runs on the OpenAI model):

| Scenario | OpenAI (USD) | Mistral (USD) | Total (USD) |
|---|---|---|---|
| M | 15 to 24 | 4 to 6 | 19 to 30 |
| H | 58 to 97 | 4 to 6 | 62 to 103 |
| H without Track E | 43 to 82 | 3 to 5 | 46 to 87 |

The OpenAI judge carries about 95% of the cost in H. Mistral prices are OpenRouter's listing for `mistral-large-4-0`; the direct Mistral API price may differ.

## Open decisions for the user

1. **API budget per provider and the judge models.** Pick two judge models from different providers. Pilot: about 4 to 5 USD in M and 15 to 18 USD in H, plus 3 to 7 USD (M) or 10 to 25 USD (H) for Track A's blind run on the 118 CTID-labelled CVEs. Scale-up: OpenAI 15 to 24 USD and Mistral 4 to 6 USD in M, or OpenAI 58 to 97 USD and Mistral 4 to 6 USD in H. These figures are estimates.
2. **Who does the human verification**, and with which review tool: a sheet, or the local data visualiser. At scale the work is about 50 hours without Track E and about 65 with it; Track A alone takes about 40 hours, anchor samples of about 30 blind items per task included.
3. **Whether t20 (NER) and t21 (catalog MCQ) get test splits in this version.** No track audited them. The CAPEC description items from Track C could form a t21 test slice if the cutoff rule is waived for CAPEC.
4. **Subject rule for t15 and t18** (and in the same way for t16 and t17): strict (actor or pattern names) or content level.
   - Under the strict rule, Track B yields nothing, and the frozen t15, t16, t17 and t18 tests fail it as well.
   - Under the content-level rule, the Track B counts above apply. Within it there is a second choice: do software names count as content? That gives 61 or 107 software bundles.
5. **Track A beyond the KEV supply.** Should the NVD tier 3 CVEs outside KEV be a second, capped and separately reported subset? Should the new AI-labelled items be reported apart from the CTID-labelled ones? Recommended: yes to both.
6. **Track D.**
   - Approve the download of about 54 MB of logs for the 2 remaining items.
   - Decide whether new Windows log categories (generator change, about 203 MB of logs) are in scope.
7. **Track E.**
   - Is t07 growth from Azure hunting queries wanted at all?
   - Licence calls on BSD-3-Clause and GPL-3.0 sources.
   - Should the df00tech set stay out?
8. **Known contamination of the existing benchmark.** Mid-training v1 and v2 carry post-cutoff ATT&CK technique IDs (T1685 and others) through pre-cutoff relationships, and 3 frozen t03 test items have T1685 gold. 41% of web seeds are undated. Decide whether to report this as a known limit or rebuild the affected rows.

## Gaps

- Models trained on MINERVA's data (R1-DART, R2-DART, `rl_r9_minervagrpo60`) were not checked, because their files are not opened under the project rule.
- The subject check sees IDs and names, so a rewrite that drops both is not found. Base-model pretraining is outside every check.
- Any training set built after 12:07 on Dec 10 needs indexing (`index_sets.py --sets <name>`) before the Phase 2 join.
- Label minutes, agreement shares and judge reasoning lengths are estimates. The pilot measures them.
