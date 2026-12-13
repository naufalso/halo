# Benchmark scale-up audit, Track C: t16 and t17 (CAPEC)

Phase 1, Dec 10 2026. No API calls, no model labelling, no frozen file changed.
Subject check: pending (`audit/subject_inventory/READY` did not exist when the counts finished).

## Result

- t16 and t17 cannot grow in their current item type. The frozen test files already hold every Example_Instances text of the held-out patterns: 39 t16 items over 29 patterns and 31 t17 items over 21 patterns. Regenerating from the catalog gives the same ID sets.
- No candidate meets the post-cutoff rule. CAPEC 3.9 (2023-01-24) is still the latest release; the upstream `capec_latest.xml` has the same sha256 as our pin. 0 of 615 patterns carry a date on or after 2025-07-01.
- Other fields of the held-out patterns can give more inputs, but they are new item types, they are as old as the training data, and they add few patterns. The number of held-out patterns (58 for t16, 46 with a CWE set for t17) limits the interval more than the number of items does.
- In the existing test runs t16 is at the floor: mean 0.000 to 0.017 over 9 runs. The seed 42 outputs nearly all name a CAPEC ID (37 to 39 of 39 per run), and at most 2 items per run score above 0. More t16 items of the same difficulty would not separate these models.

## Recommendation

No-go for growing t16 and t17. Report them inside a "CAPEC" family score with a cluster bootstrap over patterns, which needs no new items and no spend. The family score does not narrow the interval much by itself: at a mean of 0.5 and rho 0.5 its expected width is 0.32, against 0.34 for t16 and 0.39 for t17, because it rests on the same 29 patterns.

If the user waives the post-cutoff rule for CAPEC, the one extension worth building is a description-input item type (one item per pattern, a separate task ID or a separately reported slice). Ceiling after the text filters below: 43 new t16 items and 35 new t17 items, which with the frozen items is 82 over 49 patterns (t16) and 66 over 39 patterns (t17). Both stay under 100, so they remain family-only. The ceiling with every field at the smallest unit is 155 (t16) and 135 (t17), but the extra units are short or generic, they come from the same patterns, and they narrow the interval very little.

## Sources

Licence for all CAPEC rows: MITRE CAPEC Terms of Use; item text may be redistributed with the MITRE notice (already recorded in `data/manifests/sources.yaml`). File: `data/raw/catalogs/capec/capec_latest.xml`, from https://capec.mitre.org/data/xml/capec_latest.xml.

"Text-filter survivors" are counted as t16 / t17 items. Label minutes are for a person checking the input for answer leakage; the label is `source_original`, so no AI judge is needed and judge tokens are 0.

| Source | Licence, redistribution | Dated 2025-07-01 or later | Text-filter survivors | Survive the subject check | Fit | Label minutes per item | Tokens per item, two judges | Risks |
|---|---|---|---|---|---|---|---|---|
| CAPEC Example_Instances | CAPEC ToU, yes | 0 | 0 new (39 / 31 already frozen) | pending | existing | none | 0 | exhausted |
| CAPEC Description and Extended_Description | CAPEC ToU, yes | 0 | 43 / 35 | pending | same reply format and scorer, new item type (the prompt says "Attack example") | 1.0 (t16), 0.25 (t17, same text) | 0 | a definition, not an example, so a different difficulty; name words remain in most texts; t21 already asks `capec_from_description` on train and dev patterns and leaves test patterns out, so these items could instead form a t21 test slice |
| CAPEC Execution_Flow, whole flow | CAPEC ToU, yes | 0 | 8 / 8 | pending | new item type | 2.0 | 0 | long; shares wording with other patterns |
| CAPEC Execution_Flow, one attack step | CAPEC ToU, yes | 0 | 40 / 40 (20 patterns) | pending | new item type | 1.0 | 0 | a single step often fits several patterns |
| CAPEC Mitigations, grouped per pattern | CAPEC ToU, yes | 0 | 22 / 19 | pending | new task (defence text to pattern) | 1.0 | 0 | generic advice, answer often not determined |
| CAPEC Mitigations, one per item | CAPEC ToU, yes | 0 | 31 / 27 (23 and 20 patterns) | pending | new task | 0.5 | 0 | same, stronger |
| CAPEC Indicators, grouped (or single) | CAPEC ToU, yes | 0 | 3 / 3 (2 / 2) | pending | new task | 0.5 | 0 | too few to use |
| CAPEC Prerequisites, grouped (or single) | CAPEC ToU, yes | 0 | 23 / 23 (38 / 38) | pending | new task | 0.5 | 0 | conditions, not attacks; not determined |
| CTIConnect ESD, https://github.com/peng-gao-lab/CTIConnect, `data/processed/benchmarks/cticonnect_esd.jsonl` | CC-BY-4.0, test only (`train_ok: false`) | 0 (no dates) | not a source of new items | not applicable | scored with the `capec` scorer already | none | 0 | external benchmark; 90 of its 280 items have a held-out gold pattern, covering 36 of our 58 |

The label minutes are estimates, not measurements. For the recommended description option they add up to about 1 hour (43 items at 1.0 and 35 at 0.25). With no drafting model there is no `ai_agree` and `ai_disagree` split. If a leakage judge were wanted anyway, a rough estimate (characters divided by 4 for the item, plus instructions and reasoning) is 400 input and 500 output tokens per call, so 800 and 1,000 tokens per item for two judges.

## Held-out patterns and fields

558 live patterns: 469 train, 31 dev, 58 test (5 Meta, 20 Standard, 33 Detailed; 44 Draft, 14 Stable). 46 test patterns have a usable CWE set. CAPEC-434 and CAPEC-435 have no description text.

"Unique texts" is after merging identical texts among test patterns. "Basic keep" drops texts identical to a train or dev pattern's text (same field) and texts under 12 words. "Survivors" also drops texts that share a 13-gram with any CAPEC text of a train or dev pattern, or match a benchmark, a frozen test item or a Stage 3 train or dev item. The distribution is items per pattern under basic keep.

| Field and unit | Test patterns with field | Unique texts | Identical to train or dev text | Basic keep | Survivors t16 / t17 | Items per pattern (count of patterns) |
|---|---|---|---|---|---|---|
| example | 29 | 39 | 2 (frozen, see below) | 39 frozen | frozen 39 / 31 | 1: 19, 2: 10 (29 patterns have none) |
| description | 56 | 56 | 0 | 56 | 43 / 35 | 1: 56 |
| execution flow, whole | 25 | 25 | 0 | 25 | 8 / 8 | 1: 25 |
| attack step | 25 | 86 | 17 | 68 | 40 / 40 | 1: 4, 2: 5, 3: 11, 4: 4, 5: 1 |
| mitigations, grouped | 44 | 43 | 6 | 35 | 22 / 19 | 1: 35 |
| mitigation, single | 44 | 124 | 63 | 38 | 31 / 27 | 1: 18, 2: 7, 3: 2 |
| indicators, grouped | 7 | 7 | 1 | 5 | 3 / 3 | 1: 5 |
| indicator, single | 7 | 14 | 7 | 4 | 2 / 2 | 1: 4 |
| prerequisites, grouped | 51 | 50 | 7 | 35 | 23 / 23 | 1: 35 |
| prerequisite, single | 51 | 80 | 17 | 47 | 38 / 38 | 1: 27, 2: 5, 3: 2, 4: 1 |

Two of the 39 frozen example texts are also carried by another pattern. The generator keeps such a text in test and lists the other pattern as a valid answer. The CAPEC training seeds take only example texts keyed to train, so neither text is in them.

Leakage, measured mechanically only (no item was judged). The existing mask replaces the pattern name and CAPEC and CWE IDs.

| Field | Texts with the name masked | Texts that still hold at least half of the name's words | Texts that still hold all of them |
|---|---|---|---|
| example | 4 of 39 | 17 | 1 |
| description | 9 of 56 | 37 | 11 |
| execution flow | 5 of 25 | 17 | 6 |
| attack step | 7 of 86 | 35 | 6 |
| mitigations, grouped | 1 of 43 | 14 | 1 |

"Words of the name" means words longer than three letters. No Alternate_Terms string survived masking.

## Training exposure

- `scripts/stage4_midtrain_seeds.py` and `scripts/scaleup_sft1_catalog.py` build CAPEC rows from train patterns only, and drop related-pattern links to held-out patterns. The train-pattern seeds do include Description, Extended_Description, Execution_Flow, Prerequisites, Mitigations and Examples. That is why wording shared between a train pattern and a held-out pattern is in training, and why the survivor filter drops it.
- 13 rows of `t21_train.clean.jsonl` (description questions on train patterns) share a 13-gram with a held-out description candidate.
- The filters here cover CAPEC text, the benchmarks, the frozen tests and the Stage 3 train and dev files. They do not cover the mid-training, SFT, RLVR or web corpora, and they miss paraphrases. The orchestrator's join decides survival against those.

## Statistics

Items from one pattern are correlated. With cluster sizes m, intra-cluster correlation rho and n items, the design effect is 1 + (sum m^2 / sum m - 1) rho and the effective sample size is n divided by it. The widths below are the mean 95% percentile cluster-bootstrap width (400 simulated tests, 2,000 resamples of patterns, 0/1 scores, true mean 0.5, seed 42). Partial credit lowers the variance, so real widths at that mean would be somewhat smaller. The new-field rows use the 13-gram filter against CAPEC text only (one mitigation item more than the final survivors).

t16:

| Option | Items | Patterns | n_eff at rho 0.5 / 1 | Width at rho 0 | Width at rho 0.5 | Width at rho 1 |
|---|---|---|---|---|---|---|
| current test | 39 | 29 | 31.0 / 25.8 | 0.31 | 0.34 | 0.37 |
| plus description | 82 | 49 | 55.1 / 41.5 | 0.21 | 0.26 | 0.30 |
| plus description and flow | 90 | 49 | 55.9 / 40.5 | 0.20 | 0.26 | 0.30 |
| plus description, flow, mitigations, indicators | 116 | 51 | 59.3 / 39.8 | 0.18 | 0.25 | 0.30 |
| every single unit | 156 | 52 | 59.6 / 36.9 | 0.15 | 0.25 | 0.31 |
| description alone | 43 | 43 | 43 | 0.29 | 0.29 | 0.29 |

t17:

| Option | Items | Patterns | n_eff at rho 0.5 / 1 | Width at rho 0 | Width at rho 0.5 | Width at rho 1 |
|---|---|---|---|---|---|---|
| current test | 31 | 21 | 23.4 / 18.8 | 0.34 | 0.39 | 0.43 |
| plus description | 66 | 39 | 43.6 / 32.5 | 0.24 | 0.29 | 0.34 |
| plus description and flow | 74 | 40 | 44.9 / 32.2 | 0.22 | 0.29 | 0.34 |
| plus description, flow, mitigations, indicators | 97 | 41 | 48.0 / 31.9 | 0.20 | 0.28 | 0.34 |
| every single unit | 136 | 42 | 50.3 / 30.8 | 0.17 | 0.27 | 0.34 |
| description alone | 35 | 35 | 35 | 0.33 | 0.33 | 0.33 |

CAPEC family (t16 and t17 items together, one cluster per pattern; the simulation gives all items of a pattern one shared success rate):

| Option | Items | Patterns | n_eff at rho 0.5 / 1 | Width at rho 0 | Width at rho 0.5 | Width at rho 1 |
|---|---|---|---|---|---|---|
| current test | 70 | 29 | 34.8 / 23.1 | 0.23 | 0.32 | 0.39 |
| plus description | 148 | 49 | 61.4 / 38.7 | 0.16 | 0.24 | 0.31 |
| plus description and flow | 164 | 49 | 61.3 / 37.7 | 0.15 | 0.24 | 0.31 |
| plus description, flow, mitigations, indicators | 213 | 51 | 62.9 / 36.9 | 0.13 | 0.24 | 0.31 |
| every single unit | 292 | 52 | 61.6 / 34.4 | 0.11 | 0.24 | 0.33 |

With one item on every held-out pattern and rho 1, the formula width is 0.26 (58 patterns) for t16 and 0.29 (46 patterns) for t17. The correlation between items from different fields of one pattern has not been measured.

Observed on the frozen items (9 runs under `outputs/stage5/eval/*_test`, per-item score averaged over seeds, one run has one seed; 10,000 resamples):

| Set | Items, patterns | Mean score | Cluster-bootstrap width | ICC |
|---|---|---|---|---|
| t16 | 39, 29 | 0.000 to 0.017 | 0.00 to 0.05 | not meaningful at the floor |
| t17 | 31, 21 | 0.15 to 0.33 | 0.12 to 0.19 | 0.14 to 0.81 |
| CAPEC family (t16 and t17 items, clustered on pattern) | 70, 29 | 0.07 to 0.15 | 0.05 to 0.09 | negative (the two tasks differ in level) |

The family score here is the mean over items. Its narrow width comes partly from the t16 items scoring near 0, so it should be reported next to the two task scores, not in place of them.

## Method and files

All under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_C/`. Python ran on `prod` through `srun`; the decontamination used `cybercti.data.dedup` at commit 7541b40 with the Stage 3 settings (13-gram, MinHash, exact).

- `scripts/count_capec.py` to `run1/` (`counts.json`, all candidate units, probe files).
- `scripts/bootstrap.py` and `scripts/run_stats_dedup.sh` to `stats1/stats.json`, `dedup_probe_vs_eval/`, `dedup_train_vs_probe/`.
- `scripts/survivors.py` to `survivors1/`.
- `scripts/final_candidates.py` to `candidates.jsonl` (475 rows, keys only): the 70 frozen items and 405 surviving new units. Grouped and single units of one field are alternatives, so the rows are not all addable.
- `scripts/family.py` to `stats_family1/`.
- No candidate row carries a CVE key.
- `upstream/` holds the CAPEC download and archive pages and the XML fetched 2026-12-10, listed in `SOURCES.txt`.
