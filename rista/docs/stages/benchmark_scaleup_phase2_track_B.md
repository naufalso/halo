# Benchmark scale-up Phase 2 and 3, Track B: t15 attribution and t18 cited actor profile

Dec 10, 2026. Outputs are under
`$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/track_B/` (called `track_B/` below).
Code: `scripts/benchmark_scaleup_track_b.py`, tests `tests/test_benchmark_scaleup_track_b.py`.
Labels come from ATT&CK 20.1 (`label_source: source_original`). Track B makes no paid calls; the
judge cost is 0 USD for every provider, and there are no votes, agreement shares, parse rates or
evidence rates to report.

## Summary

- 117 candidates built (run3), 102 pass the full gate (gate-v2, commit 76a28a5, `--rule content`) and
  are written through the kit's provisional writer: t15 51 new items, t18 51 new items
  (`track_B/run3/provisional_3/t15_new.jsonl`, `t18_new.jsonl`).
- With the frozen items: t15 258 + 51 = 309, t18 20 + 51 = 71. The t15 time-held-out part grows from 80
  to 131 bundles (80 frozen bundles, 50 software bundles, 1 small group bundle).
- All 15 gate drops are subject drops that were expected before the build (campaign names or an
  advisory in training). No item failed the text check; one passed with a minor 13-gram overlap.
- Every new item kind scores 1.0 with the gold reply and 0.0 with a wrong reply under the existing
  scorers, so none is a new task.
- Pilot verdict: pass (`track_B/pilot_verdict.md`). Review sheets: `track_B/review/pilot/` and
  `track_B/review/scale/`.
- Warning for whoever imports the filled sheets: anchor decisions must go through the Track B
  `decisions` step before the assembler (see "After review").
- Dec 10 addition (run4): Actor profile (t18) gains 54 re-cut and 41 software dossiers, 95 of 95 pass
  the gate (`track_B/run4/provisional/t18_new.jsonl`), so Actor profile (t18) has 166 items. Sheets
  for the 95 are in `track_B/review/t18_ext/` (about 4.8 review hours).
- Dec 10 run5: 16 more new-evidence items (9 software dossiers without an owning group, 7 leftover
  group dossiers, 1 advisory drop), so Actor profile (t18) has 182. Sheets are in
  `track_B/review/t18_new_evidence/`. See the last section for the counts with and without each subset.

## Build

The builder reuses the t15 and t18 generator helpers (`build_group_mask`, `mask_group_text`, the
bundle sizes, `clean_procedure_text`) and does not change the generators or scorers. Seed 42, cutoff
2025-07-01. Item IDs start with `v2p-`.

| Subset | Kind | Built |
|---|---|---:|
| new_attack_source_t15_existing | 6 campaign-sentence bundles (C0057 to G1049, C0060 to G1054), 2 campaign descriptions, 1 group bundle of 3 sentences (G1050 Water Galura) | 9 |
| new_attack_software_bundle | bundles of post-cutoff procedure sentences of the 33 software created after the cutoff, used by one group, names absent from training in Phase 1 | 61 |
| new_attack_t18_dossier | 32 dossiers from relationships the frozen dossiers did not sample, 4 groups with exactly 2 post-cutoff relationships | 36 |
| new_attack_campaign_dossier | 8 campaigns with at least 3 post-cutoff relationships, disjoint chunks of at most 15 targets | 22 |

Counts equal Phase 1 (software bundles per group as in `audit/track_B/run3/checks/rebundle_and_recall.json`).

Changes against the frozen format, none of which touches the answer format or the scorer:
- Software bundles mask, as `[SOFTWARE]`, the names, aliases and ATT&CK IDs of the bundle's software,
  of every software used only by the answer group (or groups sharing an alias with it), and of all
  79 software ATT&CK created on or after the cutoff. The system prompt says so in one added clause;
  the user header reads "Procedure examples of malware and tools used by one threat group".
- Campaign descriptions use the header "Campaign profile, attributed to one threat group".
- t18 campaign dossiers say "Target campaign" and the system prompt names a campaign instead of a group.
- t18 distractors (all dossiers built here) leave out the target group, groups sharing an alias with
  it, and sentences that name the target. The frozen generator only leaves out the target group ID.

## Checks and scorer test

`track_B/run2/checks_all_v2/`: all 128 built items validate as `cybercti.schema.Item`, score 1.0 with
the gold reply and 0.0 with a wrong reply through `cybercti.scoring.scorers.score` with the ATT&CK
catalog, and pass the masking check. The wrong reply is a group outside `masked_group_ids` (t15) or a
claim citing a distractor sentence (t18). The masking check is independent of the masker (its own
regex per name). A first version of the check treated a software name equal to a group name
(AppleJeus) as protected; a negative test caught it and it was fixed before the reported run.

## Subject gate

Run 1 on READY_SUBJECT commit f4d5b62, `--rule content` (`track_B/run2/gate_subject_1/`): 70 pass, 58 fail.
- All 15 expected fails fail: the 8 t15 campaign items (3CX supply chain attack, Operation AkaiRyū),
  the t18 G1015 extra dossier (AA23-320A) and the 6 dossiers of C0057, C0060, C0061.
- 43 other fails, with hit contexts sampled in our own SFT, RL and frozen files (`track_B/logs/grep_hits.log`):
  - (a) 16 dossiers of C0058, C0059, C0062, C0063, C0064: only the bare campaign ID, in sft_stage2 rows
    where model reasoning enumerates IDs ("C0041? C0042? ..."). False hit.
  - (b) 8 G0069 software bundles: only the bare ID S9034, in one sft_stage2 row ("S9034? No."). False hit.
  - (c) ambiguous names: Bookworm (Debian 12 Bookworm, badge text; 4 G0129 bundles), Embargo (the
    word in German and Spanish, the Embargo Act; 3 G1053 bundles).
  - (d) Havoc (CVE-2024-41570 text about the Havoc C2 framework; 5 G0090 bundles), LAMEHUG (7 frozen
    t19 train rows cite Splunk attack_data paths `datasets/malware/lamehug/...`, also rlvr_v2_b; 3 G0007
    bundles), crashpad (Chromium and Edge Crashpad in frozen t19 train; 4 G1059 bundles).
- Orchestrator decision: (a) and (b) are false hits; the gate counts a bare post-cutoff campaign or
  software ID only with the object's name or one of the item's sentences in the same row. (c) and (d)
  stay fails (conservative reading for software names).

Run 2 on READY_SUBJECT commit 853a8ea (`track_B/run2/gate_subject_2/`): 94 of 128 pass. The 16
campaign dossiers of (a) and the 8 G0069 bundles of (b) now pass; (c) and (d) still fail.

## Rebuild without the 5 software whose names are in training (run3)

The (c) and (d) fails come from 5 of the 33 Phase 1 novel software: S1229 Havoc, S1226 BOOKWORM,
S1247 Embargo, S9035 LAMEHUG (alias PROMPTSTEAL), S9057 CRASHPAD. Their names are in training by the
gate's reading, which is stricter than the Phase 1 scan (case-sensitive ambiguous names count; the
Phase 1 scan missed lower-case `lamehug` in attack_data paths). User decision 3 builds software bundles
only from software whose names are not in training, so run3 uses the other 28 (`--exclude-software`).
The 5 stay masked, as every post-cutoff software is. The orchestrator accepted run3 as the build and
asked that no further iteration against gate results happen without asking.

| Subset | run2 built | run2 subject pass (853a8ea) | run3 built | run3 subject pass (853a8ea) |
|---|---:|---:|---:|---:|
| new_attack_source_t15_existing | 9 | 1 | 9 | 1 |
| new_attack_software_bundle | 61 | 42 | 50 | 50 |
| new_attack_t18_dossier | 36 | 35 | 36 | 35 |
| new_attack_campaign_dossier | 22 | 16 | 22 | 16 |
| total | 128 | 94 | 117 | 102 |

run3 software bundles per group: G0069 8, G0090 2, G0094 2, G0129 3, G1052 3, G1054 2, G1056 14,
G1058 5, G1059 11 (G0007 and G1053 have none left). run3 checks (`track_B/run3/checks_all/`): 117 of
117 validate, score 1.0 gold and 0.0 wrong, and pass the masking check. In run3 the only subject
fails are the 15 expected ones. run3 items count only once they also pass the full gate; they do (next section).

## Full gate (run3)

gate-v2, commit 76a28a5, `--rule content`, `track_B/run3/gate_full_1/` (125 s for 117 items on 8 CPUs).

| Subset | Candidates (run3) | Built | Gated out (reason) | Pass | Masking-check failures |
|---|---:|---:|---|---:|---:|
| new_attack_source_t15_existing | 9 | 9 | 8 subject: campaign names 3CX supply chain attack (C0057), Operation AkaiRyū (C0060) in training | 1 | 0 |
| new_attack_software_bundle | 50 | 50 | 0 | 50 | 0 |
| new_attack_t18_dossier | 36 | 36 | 1 subject: G1015_d1 cites AA23-320A, in mid-training v2 | 35 | 0 |
| new_attack_campaign_dossier | 22 | 22 | 6 subject: names of C0057, C0060, C0061 (Operation Digital Eye) in training | 16 | 0 |
| total | 117 | 117 | 15 | 102 | 0 |

Earlier stages: run2 built 128 (61 software bundles from the 33 Phase 1 novel software). In run2, 19
software bundles failed on the names of the 5 software that run3 leaves out, and run3 has 11 fewer software bundles than run2 (50 against 61). Phase 1 candidates:
t15 70 candidates (9 + 61) and t18 58 dossiers.

Text check: no item failed it. `v2p-t15_test_G1059_soft_b8` passed with a 13-gram containment of 0.026
against mid-training v2d and v2d_g30 (4 shared 13-grams, under the 0.2 floor); the writer copied it into
`meta.extra.text_overlap_minor`. 101 of the 102 passing items share 13-grams with frozen t12 to t15 or
t18 test items or the Stage 1 t18 benchmark; these are reported, not counted (same sentences by design, test against test).

## Provisional items

Written by `finalize` through `cybercti.benchlabel.items.write_provisional` into
`track_B/run3/provisional_3/` (t15 51, t18 51; `gated_out.jsonl` lists the 15 drops). `provisional/`
and `provisional_2/` are earlier finalize runs (superseded: the first lacks the text_overlap_minor copy, the second has gate_commit null because finalize read the wrong summary field). Each item carries
`benchmark_version v2-provisional`, `label_source source_original`, `subset`, `subject`, `content_keys`,
`cluster`, `drafting_models []`, `prompt_version bsu2-track-b-0.1.0`, `agreement source_original`,
`human_review pending`, and `gate {subject: pass, text: pass, gate_version gate-v2, rule content,
gate_commit 76a28a5}`. The checks on the written items (`provisional_3/check_t15`, `check_t18`): 102 of
102 pass validation, scorer and masking.

Clusters for the bootstrap (`meta.extra.cluster`, the answer group for t15, the group or campaign for
t18):

| Task | Subset | Items | Clusters |
|---|---|---:|---|
| t15 | new_attack_software_bundle | 50 | 9 groups: G0069 8, G0090 2, G0094 2, G0129 3, G1052 3, G1054 2, G1056 14, G1058 5, G1059 11 |
| t15 | new_attack_source_t15_existing | 1 | G1050 1 |
| t18 | new_attack_t18_dossier | 35 | 17 groups: G0007 1, G0082 3, G0094 1, G0099 1, G0129 2, G1044 1, G1045 2, G1048 1, G1049 1, G1051 3, G1052 3, G1053 2, G1054 2, G1055 4, G1056 2, G1057 2, G1059 4 |
| t18 | new_attack_campaign_dossier | 16 | 5 campaigns: C0058 3, C0059 2, C0062 2, C0063 4, C0064 5 |

New t15 items fall in 10 clusters and new t18 items in 22. Frozen items carry the same keys in
`meta.extra.group_id` (t15) and `target_group_id` (t18), so the assembler can cluster old and new
together; extra t18 dossiers share the cluster of the frozen dossier of their group.

Totals with the frozen items: t15 309 (258 frozen, 51 new), t18 71 (20 frozen, 51 new). t18 stays
below 100 and is reported inside its family.

## Pilot

Rules in `track_B/pilot_rules.md` (written before the first build; anchors section added on the
orchestrator's answer before the anchor export). Verdict in `track_B/pilot_verdict.md`: pass. Of the 50
pilot items, 39 pass the full gate and every check; the other 11 are on the expected-failure list
written before the build. The pilot was redrawn from run3 by the written rule after the run2 subject
results (above). No paid calls, so the default judge rules do not apply.

## Review sheets

Exported with the kit (`cybercti.benchlabel.sheets.export_review`, openpyxl 3.1.5, each workbook read
back and compared), one workbook per task, agreement `source_original`, no AI votes:
- `track_B/review/pilot/`: the 39 gated pilot items (t15 5 review rows and 16 anchors, t18 8 and 10).
- `track_B/review/scale/`: all 102 items (t15 21 review rows and 30 anchors, t18 21 and 30).
- Files per build: `review_B_t15.xlsx`, `review_B_t15.csv`, `review_B_t15_anchors.csv`, the same for
  t18, `review_rows.jsonl` and `export_summary.json`.

Columns:
- t15 review sheet: majority_label is the gold group; reviewer, decision, corrected_label, note, then
  `actor_name_leak`, `software_name_leak`, `other_leak`.
- t18 review sheet: majority_label is the gold claims JSON (techniques with sentence IDs); the extra
  columns are `target_sentence_issue`, `distractor_issue`, `other_leak`, because the target is named in
  the prompt by design.
- t15 anchor sheet: `blind_group` (the reviewer names the group from the masked text, before anything
  else), then the three leak columns and `masking_decision` (accept or reject).
- t18 anchor sheet: `blind_target_sentence_ids` (the sentence IDs that describe the target), then
  `target_sentence_issue`, `distractor_issue`, `other_leak`, `dossier_decision`.

Anchors (`track_B/anchors.json`, kit draw, seed 20261210, stratified by subset, over all 102 gated
items): t15 30 of 51 (29 software bundles, 1 small bundle), t18 30 of 51 (21 group, 9 campaign
dossiers). Anchors appear only in the anchor sheet.

## After review (for the person or worker who imports the sheets)

The kit importer turns a blind anchor label that differs from the majority into decision `correct`,
and the assembler would then replace the gold with the reviewer's blind guess. For Track B that is
wrong: the label is ATT&CK's, and a wrong blind guess means the masked text does not give the answer
away. Run the importer, then

`benchmark_scaleup_track_b.py decisions --decisions <import>/decisions.jsonl --review-rows track_B/review/scale/review_rows.jsonl --out <new file>`

and give the assembler only that output. It makes every anchor `accept`, or `reject` when the
masking or dossier decision says reject, never `correct`, and keeps `anchor_match` (blind label equal
to the gold, ATT&CK aliases counting as equal for t15) as the leak measure. The share of t15 anchors
with `anchor_match: true` is the measure of how often the masked text gives the actor away to a
person. Review-sheet decisions pass through unchanged; a `correct` there should be rare (an ATT&CK
label error). The assembler keeps `label_source: source_original` for accepted Track B items. Its default `apply_label` needs the full answer object as corrected_label: for t15 `{"groups": ["<group name>"]}`, for t18 the full `{"claims": [...]}` JSON; a bare group name is refused.

## What is left for people

- Fill the scale sheets (the pilot sheets are a subset of them; fill one or the other, not both):
  about 3 minutes per item by the Phase 1 estimate, about 5 hours for 102 items.
- Then import, run the `decisions` step, and assemble with `track_B/known_limits.jsonl`.
- Open one exported workbook in a spreadsheet program (the kit could only check it with openpyxl).

## Known limits

`track_B/known_limits.jsonl` (32 rows, one per item):
- `content_seen_in_training`: t15_test_G1015_b1, t15_test_G1015_b2, t18_test_G1015_seed42 (AA23-320A),
  t18_test_G0082_seed42 (AA20-239A).
- `unique_software_leaks_answer`: 28 frozen t15 items (17 descriptions, 11 bundles).
- 20 of the 51 new t15 items have an answer group that no model can name from training: G1056
  TeamPCP (14 software bundles), G1058 The Gentlemen (5) and G1050 Water Galura (1), the 3 groups
  Phase 1 found absent from training under the strict reading. These items measure guessing for a
  model trained before the cutoff; report the t15 score with and without them.
- The full gate ran with `sft_stage2_v4` pending (not built yet, not indexed). The 102 items need the
  gate again once that set is indexed.
- Side finding: frozen t19 train rows carry the post-cutoff malware name LAMEHUG through attack_data
  paths (passed to the orchestrator for t19).

## t18 beyond 71 items: options (count only, Dec 10)

Target: at least 100 t18 items (now 71: 20 frozen, 51 new), so about 29 more. Counts from
`track_B/t18_more/` (`scripts/count_t18_more.py`, ATT&CK 20.1, cutoff 2025-07-01). Review time uses
the Phase 1 estimate of 3 minutes per t18 dossier. Nothing was built.

| Option | Extra items | Scorer | Gate outlook (content rule) | Review |
|---|---:|---|---|---:|
| A. Post-cutoff group relationships not yet a target | 1 (G1058, 2 left over, at threshold 2) | fits | as the run3 dossiers (pass) | 0.1 h |
| B. Threshold 1: groups with exactly 1 post-cutoff relationship (G0032, G0040, G0081, G0126, G0139, G1033) | 6 | fits, but 1 target in 30 sentences makes the item nearly pass or fail | likely pass (sentence keys only) | 0.3 h |
| C. Relationships created before the cutoff, modified after, text changed since 17.1 | 7 dossiers from 48 relationships (G1048 22, G0129 7, C0055 4, G0094 4, G0047 3, G1045 3) | fits | poor: by the Stage 3 date rule these are pre-cutoff relationships; the gate ignores sentences of pre-cutoff relationships, so it cannot vouch for them; 172 of the 220 changed texts are already in the Stage 3 t12 to t14 train or dev files, and the rest may be in mid-training rows built from ATT&CK | 0.4 h |
| D. Campaigns below threshold 3 | 0 (only C0014 with 1 relationship, a 2019 campaign named in training) | fits | fail | 0 |
| E. Software dossiers, "Target software: <name>", from post-cutoff relationships of the 28 run3 novel software (all have at least 3) | 41 at 15 targets, 51 at 10 | fits mechanically (`sentence_techniques`); needs a prompt variant as the campaign dossiers did | good: the same 28 names and sentences already pass in the 50 t15 software bundles; the sentence overlap with t15 is test against test and is reported only | 2.1 to 2.6 h |
| F. Re-cut the 51 new dossiers into smaller ones (at most 8 targets instead of 15; the frozen 20 unchanged) | +33 (group 35 to 58, campaign 16 to 26), t18 104 | fits | pass (same sentences) | 1.7 h for the added items, plus re-export of the sheets |

Notes:
- 717 of the 726 post-cutoff group relationships are already targets; the 9 left are 6 singletons
  (option B), G1057 (1) and G1058 (2).
- E is the only option with new evidence on the scale needed. Its open question is the task's
  meaning: t18 is a cited actor profile, and software is not an actor. As with the campaign dossiers it
  needs a user decision, and its items would be reported as their own subset. The 28 software belong
  to 9 groups (G1059 11 software, G0069 5, G0129 3, G1056 3, G1052 2, and one each for G0090, G0094,
  G1054, G1058), so the cluster bootstrap should key on the owning group, not the software.
- F adds items but no evidence: the same 618 target relationships in smaller dossiers, so the
  effective sample barely grows; the cluster bootstrap would show it.
- A, B and C together give at most 14, and C is doubtful.

Recommendation: E at 15 targets (41 dossiers, t18 112) if the user accepts software as a target;
otherwise F (t18 104) as the fallback, stated as re-cut, not new, evidence. Each needs a build, the gate
and a re-export, and no paid calls.

## Actor profile (t18) additions: re-cut and software dossiers (run4, Dec 10)

User decision of Dec 10: Actor profile (t18) takes two more subsets, so scores can be read with and
without them. The orchestrator chose option (a): all group re-cuts, no campaign re-cut. Rules were
written before the build in `track_B/t18_ext_build_rules.md`. No paid calls.

| Subset | Items | Clusters (key) | Targets per dossier |
|---|---:|---|---|
| `new_attack_t18_recut8` | 54 | 13 groups (the group) | 8 in 45 dossiers, 3 to 6 in 9 |
| `new_attack_software_dossier` | 41 | 9 owning groups (the owning group) | 15 in 17 dossiers, 3 to 13 in 24 |

Actor profile (t18) now has 166 items: 20 frozen, 51 run3 (`provisional_3/t18_new.jsonl`) and 95
run4 (`run4/provisional/t18_new.jsonl`). This is under the 200 ceiling.

- Re-cut: the target relationships of the 31 gated run3 group dossiers with at least 3 targets
  (the threshold-2 dossiers are left as they are) are pooled per group, sorted by (created,
  relationship ID) and cut into chunks of at most 8, keeping chunks of 3 or more. Distractors are
  drawn as in run3 with a new seed per item. **Every re-cut target sentence also sits in one run3
  15-target dossier of the same group.** The subset adds dossiers, not evidence. Its cluster key is
  the group, the same key as those run3 dossiers, so the cluster bootstrap treats them as dependent.
  Report Actor profile (t18) scores with and without this subset.
- Software dossiers: the post-cutoff relationships of the 28 run3 novel software, in chunks of at most
  15 targets. The prompt is "Target software: <name>" with a system prompt naming the software, and
  the scorer is unchanged. Distractors leave out the owning group, groups sharing an alias with it,
  and sentences naming the software. Each software has exactly one owning group (checked), and the
  cluster key is that group. 6 of the 9 owning groups also key group dossiers, so those items are
  dependent too. The same software names and sentences are in the 50 Attribution (t15) software
  bundles. That test-to-test overlap is reported, not counted.
- No duplicate dossier: no run4 dossier has the same target sentence set as a frozen, run3 or other
  run4 dossier (0 duplicates). Item IDs are new: `<target>_r8d<n>` and `<software>_d<n>`.
- Checks: 95 of 95 ok. The scorer gives 1.0 to the gold reply and 0.0 to a reply citing only a
  distractor for all 95.
- Full gate (content rule), gate-v2 at 5ce3f4f: 95 of 95
  pass, 0 dropped. Five items have minor 13-gram overlap with training sets (containment at most
  0.023, at most 11 shared 13-grams): G1054_r8d2, G1056_r8d3, G1059_r8d4, S9052_d1 and S9064_d1. The
  gate reports this overlap but does not count it, and it is recorded in `text_overlap_minor`. The
  open set `sft_stage2_v4` is still pending in the gate, as in run3.
  Gate code: `git diff 76a28a5 5ce3f4f -- src scripts` in the gate worktree is empty, so run3 (gated
  at 76a28a5) and run4 were gated by the same code. The software subset was gated on its name and S ID
  (`content_keys.software_names`, `software_ids`, listed in `keys_checked`), not only its sentences.
- Kit writer: `run4/provisional/t18_new.jsonl` (95). Each item carries the gate stamp, the subset
  and the cluster.
- Anchors: `anchors.json` gains `t18:new_attack_t18_recut8` (11) and
  `t18:new_attack_software_dossier` (8). Size is round(30 x subset size / 146 new Actor profile
  (t18) items), and each draw is seeded with `Random("20261210:t18:<subset>")`. The old 30
  Attribution (t15) and 30 Actor profile (t18) anchors are unchanged (checked against the backup
  `anchors.json.20261210T172636.prev`). In the kit only `anchor_ids` reads the entries, and it takes the
  item IDs of every entry, so the importer
  needs no change.
- Review sheets for the 95 added items only: `review/t18_ext/`, with the same columns as the run3
  Actor profile (t18) sheets plus `task_name` (kit e1ad744), and 19 anchor rows. The review protocol
  is the same as for the run3 sheets: at about 3 minutes per dossier, 95 items take about 4.8 hours.
- Code: `build-t18-ext` and `extend-anchors` in `scripts/benchmark_scaleup_track_b.py`. 54 tests pass
  (`logs/pytest_5.log`). Commands are in `track_B/logs/` (`build_run4.log`, `check_run4.log`,
  `gate_full_run4.log`, `finalize_run4.log`, `extend_anchors_run4.log`, `export_t18_ext.log`).

Known limit: in a software dossier every target is a sentence about software and every distractor is
about a group, and the system prompt says so. A model can tell them apart by kind alone. The campaign
dossiers share this property. Read this subset as a citation and technique test more than a
selection test.

The option table above counted +33 for the re-cut as the net gain had the re-cut replaced the run3
dossiers. As an added subset next to them, the re-cut gives 54.

## Actor profile (t18) toward 200: options (count only, Dec 10)

Target: 200 where a source allows. Actor profile (t18) has 166, so 34 more would reach it. Counts are
in `track_B/t18_200/` (`scripts/count_t18_200.py`, `scripts/keys_t18_200.py`, ATT&CK 20.1). The gate
outlook comes from a subject-only run of the gate (gate-v2 5ce3f4f, `--rule content`) on keys-only
rows, one row per software or mitigation, in `t18_200/gate_subject_1/`. Nothing was built. Review
time is 3 minutes per dossier.

| Option | Extra items | Scorer | Gate outlook | Review | Dependence on items in the set |
|---|---:|---|---|---:|---|
| 1. Software dossiers for the 7 other post-cutoff software that pass the subject gate: Shai-Hulud (33 sentences), BACKUPOSINT (17), Kali365 (17), PHASEJAM (15), DRYHOOK (11), DynoWiper (9), LazyWiper (8) | 9 at 15 targets (14 at 8) | fits, prompt as `new_attack_software_dossier` | pass (7 of 55 software rows pass) | 0.5 h | none: new sentences. No owning group, so the cluster is the software |
| 2. Leftover group relationships: 6 groups with 1 post-cutoff relationship, G1057 (1 left), G1058 (2 left) | 8, 7 of them with one target | fits, but one target out of 30 sentences makes the item nearly pass or fail | likely pass (sentences only). The other 13 leftovers are G1015's, dropped for the advisory AA23-320A | 0.4 h | low: new targets, same group clusters |
| 3. Re-cut the 16 campaign dossiers to 8 targets | 26 | fits | pass (same sentences and names) | 1.3 h | high, as `new_attack_t18_recut8` |
| 4. Re-cut the 41 software dossiers to 8 targets | 64 | fits | pass | 3.2 h | high, as `new_attack_t18_recut8` |
| 5. Other software with post-cutoff relationships (48 more) | 0 | fits | fail: name in training (for example PUBLOAD, TONESHELL, Qilin, BRICKSTORM, Vidar, RedLine Stealer, GlassWorm) or an S ID with its name in training (PlugX, Remcos, AsyncRAT) | 0 | none |
| 6. "Target mitigation", from the 50 post-cutoff "mitigates" relationships (43 with new text, none in Stage 3 train or dev) | at most 9 (9 mitigations with 3 or more) | fits mechanically, but the prompt does not: a mitigation does not use a technique, and the task becomes Procedure→Mitigations (t14) reversed | fail under the current rule: the 9 mitigation names (pre-cutoff catalogue names such as "User Training") are counted as names. One (M1056) also fails on a sentence | 0.5 h | none, but it changes the task |
| 7. "Target campaign" from software evidence: post-cutoff sentences of software linked to a campaign (C0060 56, C0047 22, C0005 22, C0063 17, C0064 17, C0061 6) | 0 source-labelled | fits | n/a | 0 | n/a. A software sentence does not say the campaign used the technique, so the label is inferred over two links, not taken from the source |
| 8. Detection strategies (706, all created after the cutoff in ATT&CK v18) | 0 | does not fit | n/a | 0 | n/a. Each strategy detects exactly one technique, so there is no profile to extract |

**How near-duplicate the existing re-cuts are.** Each `new_attack_t18_recut8` dossier compared with
its closest run3 15-target dossier of the same group (`t18_200/recut_overlap.json`, min, mean, max):

- share of its targets also targets there: 0.63, 0.94, 1.00;
- Jaccard of the target sets: 0.25, 0.49, 0.86;
- share of its 30 sentences in that dossier: 0.10, 0.25, 0.33.

By text they are not near-duplicates (a third of the sentences at most, under the gate's 0.5
containment rule). By evidence they are: almost every target is reused. Options 3 and 4 would have
the same profile. If "near-duplicate" means reused evidence, options 3 and 4 do not count, and by
the same reading the 54 re-cut items would not count either.

**What this gives.**

- New evidence only (options 1 and 2): +17, so Actor profile (t18) reaches 183. Option 1 alone gives
  175.
- With the campaign re-cut (option 3) as well: 209. Option 4 alone would also pass 200; either needs
  the 200 ceiling applied as a cap.

No other source-labelled ATT&CK object type fits the Actor profile prompt with enough post-cutoff
evidence. Options 1 and 2 need a build, the full gate and sheets (about 0.9 review hours), with no
paid calls.

**Recommendation.** Build option 1, adding the 9 dossiers to `new_attack_software_dossier` with the
software as cluster. Optionally add option 2 as its own subset (one-target items, a weak
signal). Leave Actor profile (t18) at 175 to 183, under 200: the remaining routes either reuse
evidence or need a change to the content rule or the task.

## Actor profile (t18) new-evidence additions (run5, Dec 10)

User decision of Dec 10: build the two options from the previous section that add new evidence.
Re-cuts do not count toward 200. Rules were written before the build in
`track_B/t18_new_evidence_build_rules.md`. No paid calls.

- `new_attack_software_dossier_nogroup`: 9 dossiers from the 7 post-cutoff software that passed
  the subject gate and that no group uses: Shai-Hulud (3 dossiers: 15, 15 and 3 targets), PHASEJAM
  (15), Kali365 (15), BACKUPOSINT v9.0 APEX PREDATOR (15), DRYHOOK (11), DynoWiper (9) and LazyWiper
  (8). The prompt is the same as `new_attack_software_dossier`. The cluster key is the software
  (7 clusters), and no group is excluded from the distractors.
- `new_attack_t18_leftover`: one dossier per group from the post-cutoff group relationships not yet
  a target and not in a gated-out item. That gives 8 dossiers: G0032, G0040, G0081, G0126, G0139,
  G1033 and G1057 with 1 target each, and G1058 with 2. The 13 G1015 relationships dropped in run3
  stay out. The cluster key is the group, so these items share clusters with that group's other
  dossiers where it has them. **A one-target item nearly passes or fails**: read this subset as a
  coarse signal.
- No duplicate dossier (0). Checks: 17 of 17 ok, and the scorer gives 1.0 to the gold reply and 0.0
  to a distractor-only reply.
- Full gate (content rule, gate-v2 5ce3f4f, code identical to 76a28a5): 16 pass, 1 drop.
  `G1033_lo1` is dropped on the subject check: its one target cites the advisory AA23-341A, which is
  in `midtrain_v2_seeds_v2d` and `web_seeds`. It is reported as a drop, with no rebuild, so the
  subset has 7 items. No minor text overlap.
- Kit writer: `run5/provisional/t18_new.jsonl` (16).
- Anchors: `t18:new_attack_software_dossier_nogroup` (2) and `t18:new_attack_t18_leftover` (1), by
  round(30 x subset size / 162 new Actor profile (t18) items), seeded per subset. The 4 earlier
  entries are unchanged (checked against `anchors.json.20261210T180408.prev`).
- Sheets for the 16 added items only: `review/t18_new_evidence/`, with the `task_name` column and 3
  anchor rows. About 0.8 review hours.
- Code: `build-t18-new-evidence` in `scripts/benchmark_scaleup_track_b.py` (f70f4b4). 54 tests pass
  (`logs/pytest_6.log`).

**Actor profile (t18) by subset, read with and without each addition** (182 items):

| Subset | Items | Source | Item file |
|---|---:|---|---|
| frozen Stage 3 test | 20 | frozen | `t18_test.jsonl` |
| `new_attack_t18_dossier` | 35 | run3 | `run3/provisional_3/t18_new.jsonl` |
| `new_attack_campaign_dossier` | 16 | run3 | same file |
| `new_attack_t18_recut8` | 54 | run4, reuses run3 targets | `run4/provisional/t18_new.jsonl` |
| `new_attack_software_dossier` | 41 | run4 | same file |
| `new_attack_software_dossier_nogroup` | 9 | run5 | `run5/provisional/t18_new.jsonl` |
| `new_attack_t18_leftover` | 7 | run5, 6 of 7 with one target | same file |

| Reading | Items |
|---|---:|
| all | 182 |
| without `new_attack_t18_recut8` (new evidence only) | 128 |
| without `new_attack_t18_leftover` | 175 |
| without `new_attack_software_dossier_nogroup` | 173 |
| without both software subsets (actor targets only: groups and campaigns) | 132 |
| without recut8 and leftover | 121 |

Actor profile (t18) stays under 200. The previous section shows that the rest is reachable only by
re-cutting the same evidence or by changing the content rule or the task.

## Accepted on ATT&CK source labels (srcgt_v1, Dec 11)

User decision of Dec 11: Track B has no required human review sheet. The 213 new items of build
`rv_abd_20261210e` are accepted on their ATT&CK labels after the automatic checks. Code:
`scripts/bsu2_srcgt_track_b.py` (8ad8a97). Outputs: `track_B/srcgt_v1/`. Log:
`track_B/logs/srcgt_v1.log`. CPU only, no API calls. The build, the item files and the sheets of
earlier runs are unchanged.

### Result

| Task | New items | Accepted | Fixed | Dropped | Frozen + accepted |
|---|---:|---:|---:|---:|---:|
| Attribution (t15) | 51 | 49 | 0 | 2 | 307 |
| Actor profile (t18) | 162 | 161 | 0 | 1 | 181 |

All 3 drops are re-gate fails (subject check, SFT v4, v5 and the v5 variant): the software name
HttpTroy is listed with Kimsuky in one teacher reasoning row.

- `v2p-t15_test_G0094_soft_b0` (Attribution)
- `v2p-t15_test_G0094_soft_b1` (Attribution)
- `v2p-t18_test_S9007_d1_seed42` (Actor profile, `new_attack_software_dossier`, now 40)

No item was fixed: no accepted item had a leaking sentence to remove. `verdicts.jsonl` has one row
for each of the 213 items (outcome, reason, flags).

### Checks run on all 213

- The Track B `check` code: schema, ID and split, required fields, gold reply 1.0, wrong reply 0.0,
  actor name masking (t15), software name masking (software bundles), dossier structure (t18).
- The kit's provisional validation, and equality of prompt and answer with the build.
- Automatic forms of the sheet columns. `actor_name_leak`: the masking check. `software_name_leak`:
  the masking check for software bundles; for the one other new Attribution item, software that only
  the answer group uses (`unique_software_leaks_answer`). `target_sentence_issue` and
  `distractor_issue`: the structure check, no distractor line naming the target or an alias, no
  distractor equal to a target line. `other_leak` has no full automatic form; only technique IDs
  written in the item text and duplicate prompts were checked.
- All 213 pass these checks, with this reading for `G1050_small_b0`. A wider software check (every
  post-cutoff software, which is the software-bundle rule) flags it for naming Qilin. The item has the
  frozen format, where the documented rule counts only software that the answer group alone uses.
  Qilin has two user groups and `unique_software_mentioned` is empty, so the item is accepted and
  flagged. Weak-name hits: 0.
- No accepted Attribution or Actor profile item contains the name HttpTroy.

### Flags on accepted items (reported, not dropped)

| Flag | Attribution | Actor profile |
|---|---:|---:|
| Unnameable group (TeamPCP, The Gentlemen, Water Galura); known limit | 20 | 0 |
| Re-gate minor text overlap | 0 | 4 |
| Original gate minor text overlap | 1 | 5 |
| Bare post-cutoff ATT&CK ID in a training ID list (reported, not counted) | 6 | 21 |
| At least one gold technique created after the cutoff | 0 | 70 |
| Leftover dossier with 1 target (6) or 2 targets (1) | 0 | 7 |
| Target line naming a software that run3 left out as seen in training (Embargo 3, LAMEHUG 1) | 0 | 4 |
| Target line that does not name the group (`G0007_t2`, one of its lines) | 0 | 1 |
| Names Qilin, used by two groups including the answer (`G1050_small_b0`) | 1 | 0 |

Rows can overlap. The 4 items naming Embargo or LAMEHUG are group dossiers that passed
the gate; the rule that excluded those names was applied to software bundles and software dossiers.

### Leftover dossiers and the G1058 item

Neither the items nor the scorer are broken, so all 7 stay.

- A miss of 0.0667 is the scorer's partial credit: the model cites the right sentence with another
  technique of the same tactic. Claim precision is 0.2, recall is 0.2 x 0.2 = 0.04, so F1 is 0.0667.
  The same recall rule (evidence credit times technique credit) applies to every Actor profile item;
  the scorer is unchanged.
- Five one-target items (G0032, G0040, G0081, G0126, G0139) have the gold T1680, which ATT&CK
  created on 2025-09-25. The saved replies read for four models answer T1082 or T1083. On 26 scored
  models, 0.0667 occurs 5 to 18 times per item; 3 models score 1.0 on the G0139 item.
- The G1058 item is easy, not broken. It is not right for every model: 8 of 26 score 1.0. All 8
  are in the re-evaluation table of `benchmark_scaleup_phase2.md`, where the other 3 of the 11 models
  score less (Nemotron-3.5-Super 0.68, the two MT-v2 runs 0.5).
- Six items whose gold techniques were all created after the cutoff (those five and `G1044_t2`) carry
  the known limit `gold_technique_created_after_cutoff`.

### Files and use

- `items/t15_new.jsonl`, `items/t18_new.jsonl`: the accepted items, same subset names,
  `label_source: source_original` (the assembler's value for ATT&CK source labels),
  `human_review: pending`, `review_status: accepted_without_review`, flags in `srcgt_flags` and
  `regate_flag`.
- `known_limits_new.jsonl`: 26 rows (20 unnameable, 6 post-cutoff gold). Use it with
  `track_B/known_limits.jsonl`.
- `decisions.jsonl` and `decisions_trackb.jsonl` (after the `decisions` step): 3 `reject` rows and no
  `accept` rows, because the assembler records an `accept` as a human review.
- Assemble either from `items/` with both known-limit files, or from the original item files with
  `decisions_trackb.jsonl`. Both were tried in `srcgt_v1/assemble_check/` (check builds only) and
  give the same IDs. The published scores still include the 3 dropped items until a new build is
  assembled and rescored.

### Human time

Required: 0 hours. Optional spot check: `track_B/review/spot10_v1/` (xlsx and csv, 10 accepted items
per task, seed 20261211, labels shown), 20 items x 3 minutes = 1 hour. Rows rejected there must go
through the importer and the `decisions` step like any other sheet. The earlier Track B sheets are no
longer needed.
