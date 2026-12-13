# Benchmark scale-up Phase 2, Track E: KQL→Technique (t07) from hunting queries (stopped)

Date: Dec 10 2026. Branch `naufalso/bsu2-track-e`. Cutoff 2025-07-01, ATT&CK 20.1.

## Status

Stopped by user decision (17:30, Dec 10): the target per task is at least 100 and up to 200 test items, and KQL→Technique (t07) already has 576. **The items built here are not used.** No item enters a test file or a provisional build, no review sheet was exported, no pilot verdict exists and nothing was scaled. KQL→Technique stays at its 576 frozen items.

## What was done

- Builder: `src/cybercti/data/t07_hunting.py` and `scripts/benchmark_scaleup_track_e.py`, tests `tests/test_benchmark_scaleup_track_e.py` (6 pass). Same system prompt, user template, ID masking, truncation and answer format as `cybercti.tasks.t07` (KQL→Technique). The gold is the first source tag, all 1 to 3 tags are accepted (`label_source: source_original`).
- In the other repositories, comment lines, ATT&CK sections and tables that state the tag are removed before masking. Azure queries are treated as the frozen generator treats them, so 6 items keep a `MITRE ATT&CK: [TECHNIQUE_ID] - <name>` comment.
- Build, copy check, both gates, pilot draw (50) and anchor draw (30) ran. The pilot votes were started and stopped partway.
- The `items`, `export`, `apply` and `assemble` steps of the script never ran on real data. `apply` has a unit test.

## Counts per source

| Source | Licence | Phase 1 candidates | Copy of a pre-cutoff query | Same ID as a pre-cutoff query | Duplicate candidate | Built | Gate failed | Passed both gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Azure-Sentinel hunting queries | MIT | 381 | 25 | 1 | 8 | 347 | 5 | 342 |
| a2awais/Threat-Hunting | MIT | 75 | 0 | 0 | 0 | 75 | 3 | 72 |
| ridgelinecyberdefence/Enterprise-Detection-Engineering | Apache-2.0 | 31 | 0 | 0 | 0 | 31 | 0 | 31 |
| Bert-JanP/Hunting-Queries-Detection-Rules | BSD-3-Clause | 16 | 0 | 0 | 0 | 16 | 1 | 15 |
| NVISOsecurity/Detection-and-Hunting-Queries | MIT | 12 | 0 | 0 | 0 | 12 | 0 | 12 |
| alexverboon/Hunting-Queries-Detection-Rules | MIT | 11 | 0 | 0 | 0 | 11 | 0 | 11 |
| azurebeard/kql-library | MIT | 6 | 0 | 0 | 0 | 6 | 0 | 6 |
| Aamir-Muhammad/KQL-Queries | MIT | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| Total | | 533 | 25 | 1 | 8 | 499 | 9 | 490 |

490 passing items (342 Azure, 148 other) is above the Phase 1 estimate of 250 to 320 Azure and about 100 other. The estimate had subtracted reporting-style names and an assumed share of review rejections; neither was applied here (41 passing items have a reporting word in the name, 39 of them from Azure).

Licence files and commits are recorded in `build/sources.json` (Azure-Sentinel pin `8edae659`). Not used: anvilogic armory and LOLBAS (GPL-3.0), df00tech (excluded by decision), and ThreatDefence (MIT, left out on quality in Phase 1).

Of the 490, 94 have a gold technique name in the text and 40 carry a `known_limit` for a gold technique created after the cutoff.

## Copy check against pre-cutoff queries

The 2,273 pre-cutoff Azure hunting query files at the pin were downloaded (coordinator approval, `fetched_20261210/`, none failed). The pool also holds 1,942 pre-cutoff analytic rules and 2,242 pre-cutoff queries of the cloned repositories. A candidate is dropped when it shares a rule ID with a pre-cutoff Sentinel query, or when at least half of its 13-token grams are in one pool query.

| Rule | Dropped |
|---|---:|
| Identical or fully contained (1.00) | 9 |
| Containment 0.80 to 0.99 | 6 |
| Containment 0.50 to 0.79 | 10 |
| Same rule ID | 1 |

All 26 matched the pre-cutoff hunting files. A build without those files gave 524 items against 499 with them. So the Phase 1 dating (path, rename and blob history) passes some old Azure hunting queries as new. Any later use of these folders needs this content check.

## Gates

- Subject gate (strict, rule IDs, paths, rule names and CVE IDs as keys): 8 of 499 fail. Seven fail on the rule name as a phrase, and several of those names are generic ("Spam emails", "Access Token Manipulation", "Suspicious Scheduled task"). One fails on CVE-2023-46604.
- Full gate: the same 8, and 1 on text overlap. 9 passing items carry `text_overlap_minor`.
- Positive control: 5 frozen KQL→Technique training rules, all 5 fail.

## Pilot rules

Written before the first paid call: `pilot_rules.md` and `pilot_rules_addendum_20261210.md` in the output folder. Three voters judge the primary tag yes or no and name their own technique. Majority yes would enter the test file; anything else would wait for a person. Pass bars: usage on every call, API errors at most 5%, parse failures at most 5%, evidence at least 90%, a majority for at least 70%, majority yes for at least 50%, and the projected cost within OpenAI 14, Meta 14, Baseten 6 USD. The addendum sets the V3 output limit to 32768 and asks for whole-line evidence.

## Paid calls and spend

Ledger, track E, after the run was stopped:

| Provider | Model | Settled calls | Settled USD | Open reservations | Reserved USD | Upper bound USD |
|---|---|---:|---:|---:|---:|---:|
| OpenAI | gpt-6.2-sol | 59 | 0.2065 | 0 | 0 | 0.2065 |
| Meta | muse-spark-1.3 | 18 | 0.2585 | 8 | 0.2896 | 0.5481 |
| Baseten | DeepSeek-V4-Pro-0813 | 0 | 0 | 1 | 0.1305 | 0.1305 |

The open reservations belong to calls that were in flight when the job was stopped. The kit books them at the reserved amount once they are stale, so the track's total is at most 0.885 USD.

The partial votes (`pilot/votes/`) cover 50 items by V1 and 17 by V2, none by V3, so no item has three votes. They label nothing.

- V1: 43 of 50 parsed, 32 of those said yes, 42 had checkable evidence.
- V2: 17 of 17 parsed, 10 said yes, 17 had checkable evidence, no content refusal.

## Defect to fix before any later use

All 7 V1 parse failures are `"technique": null`: the voter found the tag unsupported and named no technique, and the parser requires one. At 14% this would have failed the parse rule. The prompt should say what to answer when no technique fits, and `parse_vote` should record it as none.

## Left for people

Nothing to review for Track E.

## Paths

Under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/track_E/`:

- `NOT_USED.txt`, `NOT_TRAINING_DATA.txt`
- `build/` (items before the gate, drops, licence records), `gate_subject/`, `gate_control/`, `gate_full/`
- `pool/` (passing items, known limits, pilot and scale requests), `anchors.json`
- `pilot/votes/` (partial), `fetched_20261210/`, `scripts/`, `logs/`
- `build_try1/`, `build_try2/`, `gate_try2_*/` (earlier builds without the copy check, superseded)
