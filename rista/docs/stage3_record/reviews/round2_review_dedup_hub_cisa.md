## PR #4 round 2 review: 3 real problems (1 high, 2 medium), plus 4 low ones

The dedup output is consistent, and the `--update` run would replace the right datasets. The serious problem is the CISA classifier: 10 advisories labelled `us_gov` contain third-party or foreign content, and the planned `--update` would leave all 10 on the training repo.

Nothing was edited and no git writes were made; `git status` is clean. Scratch scripts and logs are in `outputs/stage3/review/r2/`, which is gitignored. Every Python run used `srun` on `prod`. The six relevant test files pass (54 passed).

### What I checked and found correct
- **Dedup output in `data/processed/stage3/2025-07-01/dedup`:**
  - `removed_ids.jsonl` has 104,346 rows: 101,452 ngram, 10 exact, 3 train_exact, 2,559 cve_id, 320 sentence_exact, 2 answer_ngram. No (file, id) pair or id repeats, and no row names a `_test` file.
  - For all 34 train/dev files, each `*.clean.jsonl` is the built file minus the removed IDs, line for line and byte for byte, in order.
  - Report totals agree: checked 438,232, removed 104,346, kept 333,886, `post_dedup_removed` 2,881. Per-file `kept` equals the clean line counts.
  - `core_overlap.json` (2,879 rows) and `answer_overlap.json` (2 rows) match the rows in `removed_ids.jsonl`.
- **Test files are untouched.** Every `*_test.jsonl` matches its sha in `build_report.json` (all tasks at 87d34c9, not dirty). Phase B test files are identical to phase A. Only t15 and t18 train/dev differ from phase A, as the blocklist intends.
- **Blocklist.** The phase B t12-t14 removals give exactly the 285 keys in the blocklist, and none falls outside its 289 relationship IDs. `removed_ids_sha256` matches the phase A file.
- **Independent CVE pass.** No clean t01-t06 item has a subject CVE that appears anywhere in a benchmark or test item, including answers and meta.
- **Simulated `--update` dry run**, with a fake Hub file list (see the caveat below):
  - 41 datasets change. 28 train/dev parquets go to the train repo (all except t13_dev, t14_dev, t17 and t19) and 13 test parquets to the bench repo.
  - 10 keep their old entries and revisions: t13_dev, t13_test, t14_dev, t14_test, t17_*, t19_*.
  - The train repo also gets 6 reports, 4 manifests, README, NOTICE and 2 raw files (`cisa_advisories/advisories.jsonl`, `FETCH.txt`).
  - 19 CISA `.md` files would be deleted, all now labelled `joint_review_needed` or `third_party`.
  - No dataset appears or disappears. No test parquet or test text is staged for the train repo; the staged reports have no Train or Matched text.
  - Caveat: the fake Hub listing was rebuilt from `datasets.yaml` and `hub_stage3.yaml`, so the clash check passing is not independent evidence of what is actually on the Hub.

### Findings, most severe first

**1. High: 10 advisories labelled `us_gov` contain third-party or foreign content** (`scripts/fetch_cisa_advisories.py:640` `_COAUTHOR_LINE_RE`, `:674` `_CONTRIBUTOR_RE`).
- Re-running the current code on all 178 rows gives 0 differences from the file, and all 10 come out `us_gov`.
- "X contributed to this advisory" is labelled `third_party`. "would like to thank X for their contributions to this CSA" and "acknowledge X for its contributions" say the same thing but match neither regex. Nine pages are affected:
  - AA21-062A (Microsoft, Volexity), AA21-110A (Ivanti), AA21-287A (Dragos, WaterISAC)
  - AA22-103A (Dragos, Mandiant, Microsoft, Palo Alto Networks, Schneider Electric)
  - AA22-187A (Stairwell), AA22-277A (Mandiant), AA22-294A (CrowdStrike, Health-ISAC)
  - AA22-335A (BlackBerry, ESET, NCFTA, Palo Alto Networks, PRODAFT), AA23-039A (VMware)
- AA21-062A also reproduces Volexity's YARA rules (line 199) and says its TTPs are "sourced from a blog post from Volexity" (line 122).
- AA20-302A embeds eight YARA rules with `author = "NCSC"` (UK, lines 163-427).
- The planned `--update` would keep all 10 in the raw mirror, and they stay marked as usable per item.
- **Fix:**
  - Add `(?:thank|acknowledge)\b[^.\n]*\bcontributions?\s+to\s+this` to both regexes.
  - Relabel AA20-302A and AA21-062A by hand, or flag embedded third-party signatures such as `author = "NCSC"` or "has also provided the following YARA".
  - Relabel offline and update the counts in `sources.yaml` (us_gov becomes 85) and `FETCH.txt`.
  - Then `--update` deletes 29 files instead of 19.

**2. Medium: `--update` deletes only at HEAD** (`scripts/push_stage3_to_hub.py:562`, `:622`).
- The 19 (soon 29) CISA pages stay downloadable at the earlier train revisions d0fbb12 and 2003472.
- Those revisions also keep the train sets from before the core-overlap step and the dedup reports with quoted test text (the `reports_fix` commit aae1e13 also replaced them at HEAD only).
- This conflicts with "not used or uploaded" and with "the training repo must not hold test text" if the repo is ever made public.
- The 10 unchanged entries in `datasets.yaml` still pin those old revisions, so the history cannot be squashed without re-pinning them.
- **Fix:** after the update, squash the train repo history (`super_squash_history`), then re-pin `hf_revision` for every CyberCTI-Train entry and the train revision in the new `hub_stage3.yaml` upload to the squashed commit.

**3. Medium: a missing benchmark file shrinks dedup silently** (`src/cybercti/data/dedup.py:1487-1504`, `stage3_freeze.sbatch:62`, `stage3_dedup.sbatch:72`).
- `verify_manifest_sha256` checks only the files the glob finds. In a checkout missing one benchmark JSONL, dedup and core-overlap run against fewer benchmarks with no error.
- Today it is fine: 31 manifest entries and 31 files.
- **Fix:** also fail when a `datasets.yaml` entry whose `local_path` is under `data/processed/benchmarks/` is not among the files.

**4. Low: AA21-243A is wrongly excluded.** It is by FBI and CISA only but labelled `third_party` (MS-ISAC). Line 130 matches "joint advisory", and the same line cites the "CISA-MS-ISAC Joint Ransomware Guide", so the MS-ISAC rule fires. The other MS-ISAC exclusions I checked are real co-authorships. **Fix:** relabel it by hand, or skip lines that cite another publication before matching agencies.

**5. Low: `data/raw/sources/cisa_advisories/REPORT.md` still gives the old counts** (lines 82-84 and 129: 114/39/25). It is mirrored to the Hub, while `FETCH.txt` has 95/41/42. **Fix:** regenerate it or add a note.

**6. Low: the card and the freeze doc leave out steps.**
- The dataset card (`push_stage3_to_hub.py:304`) describes only 13-gram, MinHash and exact matching. It leaves out the core-overlap step (CVE and sentence matches) and the t19 answer check.
- `docs/stages/03_data_and_generators.md` lines 54 and 56 (Freeze procedure) also leave out the core-overlap step.
- **Fix:** one sentence in each.

**7. Low: 24 train/dev items keep a description identical to a test item's** (`core_overlap.json`: `description_match_recall` `test_other_cve:missed_short: 24`). Each has the same `Description:` line as a test item about a different CVE, under the 12-word minimum. This follows the documented rule, but it is identical text. **Fix:** treat an identical whole `Description:` line as a match whatever its length.

Also minor: `check_clean` (`push_stage3_to_hub.py:165`) compares IDs, not lines, so its docstring overstates what it catches. I confirmed the bytes match today.

Nothing else of note in `stage3_core_overlap.py`, `apply_post_dedup_removals`, `stage3_answer_overlap.py`, `make_attack_blocklist.py`, `STAGE3_TEST_PATH_RE` / `stale_repo_files`, `raw_to_delete`, `clashing_paths` or the manifest bookkeeping. The 19 newly excluded CISA pages are all correctly excluded.
