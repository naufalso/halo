# Benchmark scale-up Phase 2, task G: decontamination gate and training blocklist

Outputs: `outputs/benchmark_scaleup/phase2/gate/` and `outputs/benchmark_scaleup/phase2/blocklist/`
(both not in git). Code: `scripts/benchmark_scaleup_gate.py`, `scripts/benchmark_scaleup_gate_index.py`,
`scripts/benchmark_scaleup_blocklist.py`, `src/cybercti/benchgate/`, tests `tests/test_benchgate_*.py`
(11 pass). No paid calls. No training set, frozen file or manifest pin was changed.

## Sets indexed

`gate/sets_phase2.json` records 30 sets and 142 files (path, rows, bytes, mtime, sha256, index time).
The 25 Phase 1 sets were unchanged and were copied from the Phase 1 inventory. Five sets are new:

| Set | Rows | Why |
|---|---:|---|
| knowledge_v1_mix (`scaleup/knowledge_v1/mix/midtrain-00000.jsonl`) | 29,853 | training set built after Dec 10 12:07 |
| knowledge_v1_rows (knowledge, knowledge_labelx, knowledge.r0) | 67,162 | its source rows |
| sft_v3_stage1_cc_off | 3,025 | SFT v3 files built after 12:07 |
| sft_v3_stage2_cc | 1,676 | same |
| rl_smoke_v2_items (smoke_items, shards_cti, gate_select_cti_nocaps) | 10,091 | RL prompt sets built after 12:07 |

The re-evaluated models' sets were already in Phase 1: RISTA (corpus/v1-chat, R9 SFT), the R9 RL
prompt set, and the SFT Stage 1/2 v3 full models. Base has none. Not indexed: Hub staging parquet
copies of indexed files, the rl_smoke_v2 prescreen and run outputs, teacher_baseten raw outputs, the
sft_v3_train bake check, the stage5 RL gate prescreen and run logs. None of these are training
inputs. `sft_stage2_v4` (`sft_stage2/final/cti_traces_v4-tok25/`) is pending: the folder did not
exist on Dec 10. Once its `token_cap_report.json` exists, the gate refuses to run until it is indexed
(see `gate/README.md`).

## Gate design

The subject check ports Phase 1's key extraction and name matching. On all 26,758 Phase 1
candidates the Phase 1 columns match `audit/join_final` exactly, and the new sets add no hit.

- **Strict rule.** Every key counts, and G, C and S IDs are expanded to all their aliases.
  Ambiguous names (for example Havoc, Bookworm, Embargo) count case-sensitively.
- **Content rule (Track B).** Uses `content_keys`. Answer group IDs and names are dropped. Campaign,
  software, advisory, rule and sentence keys are kept. A bare C or S ID of an object created on or
  after 2025-07-01 counts only in rows that also hold its name or alias, or one of the item's
  sentences (`subject_index/post_cutoff_id_rows.json`).
- **Frozen splits.** Frozen train and dev count as training.

The text check uses Stage 3's parameters: 13-gram, 5-gram shingles, MinHash with 128 permutations
and Jaccard 0.8, exact match, and per-file templates. It runs in the reverse direction, items
against about 3.5M indexed rows. The index covers 169 files (16 GB) and took 5 minutes to build on
16 CPUs. It differs from Stage 3 in three places:

1. A 13-gram-only hit fails at containment of 0.2 or more. A hit below 0.2 is recorded as
   `text_overlap_minor`, and the summary also gives the count under Stage 3's any-13-gram rule.
2. Overlap with another task's test split is reported, not failed.
3. `benchmarks/t18_test`, `sigmahq_t10_test` and `sigmahq_t11_test` are our own test sets. They
   take the frozen-test rule of their task.

I fixed two bugs found by the frozen check:

- Task templates had been pooled over a task's train, dev and test files. This raised the DF
  threshold and kept VulDB and kernel boilerplate as content. They are now computed per file.
- The three in-house test sets were counted as public benchmarks.

## Changes from decisions on Dec 10

Under the bare-ID rule, Track B run2 rises to 94 of 128 passing (was 70). The 16 t18 dossiers of
C0058, C0059, C0062, C0063 and C0064 and the 8 G0069 (S9034) bundles now pass.

The hits for those five campaign IDs are all teacher reasoning rows that list IDs as guesses
(`C0041? ... C0066?`): 20 or 19 rows in sft_compare_other, 6 or 7 in Stage 2 v3/v3a, 3 in ts25 and
2 in sft_v2. The S9034 hit is one `S9034? No.` row.

The 12 ambiguous-name bundles still fail:

- **Havoc:** Havoc C2 framework mentions and CVE-2024-41570 Q&A, in redsage_cfw seeds, midtrain
  v2d/g30 and web seeds.
- **Bookworm:** Unit 42 pages and teacher reasoning.
- **Embargo:** Nemotron chat rows about trade embargoes and garnishment (unrelated senses), plus
  ransomware reports in web seeds.

A looser rule that ignores ambiguous names would let these 12 pass.

The 27 Track A Phase 1 survivors that fail on frozen train/dev are 9 distinct KEV CVEs, each in
t01, t02 and t03. The CVEs are named in Stage 3 train or dev rows of other subjects.

- 12 rows (4 CVEs × 3 tasks) come from cisa_kev (tiers 1 to 3): CVE-2025-61882, CVE-2025-61884,
  CVE-2025-9377 and CVE-2026-24061. Phase 1 found 5 such KEV CVEs. The fifth, CVE-2025-59287,
  already failed Phase 1 on an RLVR v2 prompt, so it is not among the 27. Phase 1's "319 per task
  if train and dev count" is the same finding.
- 15 rows (5 CVEs × 3 tasks) come from cisa_kev_old_cve (KEV entries added after the cutoff for
  older CVEs): CVE-2019-1068, CVE-2019-19006, CVE-2022-48503, CVE-2023-25915 and CVE-2023-50224.
- No NVD tier 3 rows fail.

## Frozen test check (gate-v2, commit 0af22a7)

| Input | Rule | Rows | Pass | Pass, Stage 3 any-13-gram rule | Fail: subject / text |
|---|---|---:|---:|---:|---|
| frozen t01 test | strict | 118 | 83 | 74 | 13 / 24 |
| frozen t15 test | strict | 258 | 0 | 0 | 258 / 3 |
| frozen t15 test | content | 258 | 60 | 60 | 198 / 3 (158 have no key left) |
| Track B run2 items | content | 128 | 94 | 94 | 34 / 0 |
| Track B run3 items | content | 117 | 102 | 101 | 15 / 0 |

Tracks A, D and E had no Items to gate yet, so they have no counts under either rule.

As expected, every t15 row under strict has at least one counted name hit. The t01 result was not
expected. Its 24 text-failing rows (`checks/recount_r4.py`) are:

- 17 near-duplicates (MinHash, or containment of 0.5 or more) of AthenaBench vsp/rcm or CTIBench
  items that carry the same NVD descriptions. The frozen t01 test shares CVEs with those public
  benchmarks.
- 2 rows, one pair inside t01 test that shares a description (CVE-2025-20281 and CVE-2025-20337).
- 5 rows whose 13-gram containment is between 0.2 and 0.5.

The floor uses the usual containment: shared 13-grams in the best single row of each file, not the
union across rows and sets (orchestrator decision of Dec 10). A union across sets is higher for
boilerplate-heavy items: t01_test_CVE-2024-0769 passes at 0.124 in its best row but reaches 0.256
when its recorded VulDB boilerplate 13-grams are combined across 17 sets. It is the only one of the
10 minor-overlap passes that reaches 0.2 this way. That union is a lower bound, since only the best
row's hashes (at most 64) are stored.

The most frequent 13-grams below the floor are:

- the VulDB line "the exploit has been disclosed to the public and may be used";
- a Zyxel firmware string;
- a browser user-agent string;
- the pre-cutoff ATT&CK procedure "Star Blizzard has registered impersonation email accounts to
  spoof experts" (`checks/top_minor_spans_r4.json`).

**Run time.** 5,000 frozen t04 items take 30.5 s on 16 CPUs, which is 6.1 s per 1,000 items. Of
that, about 22 s is the fixed cost of loading the index. The subject check alone ran 27,000
candidates in under 60 s.

## Blocklists

`blocklist/post_cutoff_technique_rows.jsonl` has 17,001 rows. They carry any of 39 technique or
tactic IDs that ATT&CK 20.1 created on or after 2025-07-01, or CVE-2023-44354. Phase 1's list and
the created-date list are the same 39 IDs. Rows per set:

| Set | Rows | CVE-2023-44354 rows |
|---|---:|---:|
| midtrain v1 (corpus/v1-chat) | 3,469 | 0 |
| midtrain v2d_g30 | 5,438 | 1 |
| midtrain v2d | 5,438 | 1 |
| midtrain v2 seeds v2c | 277 | 1 |
| midtrain v2 seeds v2d | 277 | 1 |
| frozen train/dev | 1,375 | 0 |
| sft_compare_other | 349 | 0 |
| rlvr_v2_b | 60 | 0 |
| knowledge_v1_mix | 60 | 0 |
| rl_smoke_v2_items | 53 | 0 |
| sft_stage2 v3 | 40 | 0 |
| sft_stage2 v3a | 40 | 0 |
| sft_stage2 ts25 | 38 | 0 |
| sft_v2 | 35 | 0 |
| rl_r9_dapo60 | 13 | 0 |
| sft_stage1 final, provisional, v3 and v3a | 9 each | 0 |
| web_seeds | 3 | 3 |

The ID counts equal Phase 1 in every set: 3,469 for v1 and 5,437 for v2d_g30. The extra row in
v2d_g30 and v2d is the CVE-2023-44354 row. knowledge_v1_rows and the sft_v3 cc sets have none.

`blocklist/benchmark_v2_items.jsonl` is an append-only updater keyed by item ID and prompt hash.
No assembler output existed yet. A trial on Track B run2 added 128 rows, then 0 on a re-run.

## Best-row containment recheck (Dec 12)

The text index keeps, for a training or web_seed file, only the first row of each 13-gram. The
containment the gate computed for the best row was therefore a lower bound: an item held whole by a
later row, whose 13-grams first appeared across earlier rows (for example overlapping chunks of the
same page), could score under 0.2 and pass (PR #11 review, finding 1). Benchmark, frozen train and
dev, and frozen test files keep every (13-gram, row) pair and were not affected.

- Fix (`cybercti.benchgate.text`, `TextGate._recheck_rows`): for every 13-gram hit under the floor
  in a training or web_seed file, the gate reads every row of that file again with all of its
  13-grams and takes the true best row. The query keeps only the item's 13-grams that the index
  holds, so the file's templates stay out, as before. A reason that reaches 0.2 becomes counted and
  the item fails. Every rechecked reason records `first_row_ratio` and `rows_rechecked`. A source
  with an unknown role now raises an error instead of being treated as not counted. Test:
  `test_text_gate_rechecks_rows_after_a_chunked_copy` (seven overlapping chunks before a full copy:
  the first-row value is under 0.2, the recheck finds the full copy above it).
- Rescan of the frozen v2 (CPU job on prod, 48 s on 32 CPUs, folder
  `phase2/rescan_containment_20261212T051945Z/`, code `scripts/bsu2_rescan_containment.py`): the 277
  new items in v2 task means against every row of the 155 counted files (4,560,981 rows: every
  training, web_seed, frozen train and dev, and benchmark file of the gate index, plus RL v5 train
  items, SFT Stage 2 v4, v5, v5.1 and v5.1 + NER with their CC BY-SA files). No item reaches 0.2.
  The highest true containment is 0.1596 (a Sigma rule writing item, answer 13-grams, unchanged
  from the gate). Only the 54 items that carry `text_overlap_minor` share any 13-gram with any of
  these files. For 2 of them the true value is above the recorded one, both far under the floor:
  `v2p-t19_test_69fe4cb7..._seed42` 0.0202 to 0.0404 (sft_compare_other) and
  `v2p-t19_test_9bb17e12..._seed42` 0.0153 to 0.0229 (SFT Stage 2 v5.1 + NER, a set the gate did not
  index). Positive control: 3 frozen Procedure→Technique train items queried under a new id reach
  1.0. The frozen v2 needs no change for this finding.
