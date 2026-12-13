All five findings are fixed. On a copy of the frozen 2025-07-01 data, the new step removes another 2,883 train/dev items: 2,569 for `cve_id` and 314 for `sentence_exact`. 1,647 of the `cve_id` removals come from CVEs an against item only mentions, which is lower precision (details below). 21 tests in my three files pass, 22 including one new blocklist test, and `ruff check` is clean. Nothing under `data/` changed: the dedup hashes still match and `find -newer` lists no files. I did not commit, re-freeze or touch docs.

## Finding 1 (HIGH): new step `scripts/stage3_core_overlap.py`
- **Where it runs:** after `dedup --write-clean` and before answer-overlap, in both phases of the freeze job. In phase A this means the ATT&CK blocklist now also gets the core-overlap removals from t12 to t14.
- **Output:** it appends rows to `removed_ids.jsonl`, rewrites `*.clean.jsonl`, writes `core_overlap.json` (no quoted text) and updates the report totals. `--samples-out` writes samples with text, for review only.
- **Code:** `subject_cves` :79, `against_cves` :87, `is_prose` :103, `mask_digits` :111, `text_units` :116, `_max_into` :177, `find_overlaps` :187.
- **`cve_id`:** the train side uses only the item's own subject CVE (`meta.source_id`, else its `CVE ID:` line). The against side uses `source_id` plus every CVE in the user text. `--cve-scope subject` narrows the against side to subject CVEs only.

**How `sentence_exact` differs from what you specified.** Each change was needed after looking at samples:
- **Prose units only.** A unit must be at least 12 words and mostly plain words. Without this, Splunk field lists caused 60 t08 false removals.
- **Normalisation.** All punctuation is stripped, not only at the ends. A leading `Label:` of up to four words is dropped from each line, so `Description: X` matches `CVE description:\nX`.
- **Boilerplate is counted on a digit-masked form.** Without the mask, the t19 scaffold line "tag the rule with attack.t1218, …" caused 52 false removals.
- **K counts distinct lines, not items.** Counting items would discard the very duplicates we want, because one description recurs across t04/t05/t06 and across RCM/VSP. Scaffold lines are caught by a separate per-file limit: more than max(M=10, 0.1% of the file) items, which is about 120 for t04/t05 test.
- **One shared sentence is not enough.** An item is removed if a whole line is shared, or if at least 2 sentences are. Single shared sentences were almost all stock text with a product filled in, for example "A vulnerability was found in Campcodes … 1.0." or the Wordfence "This makes it possible for authenticated attackers…". `--min-sentences 1` restores your literal rule.
- **Choice of K=3 and M:** K barely matters (sentence removals are 312, 314 and 321 at K=1, 3 and 10). M=10 with the share limit gives 314. A flat M=100 gives 455, but that brings back 122 t19 and 19 t07 scaffold false positives, so I kept M=10 plus the share limit.

**Measured effect on the frozen data** (current benchmarks, `outputs/stage3/review/dedupfix/run_share/`):

| Task | `cve_id`, subject CVE | `cve_id`, mention only | `sentence_exact`, whole line | `sentence_exact`, 2+ sentences |
|---|---|---|---|---|
| t01 | 0 | 49 | 0 | 0 |
| t02 | 0 | 48 | 0 | 0 |
| t03 | 0 | 25 | 0 | 0 |
| t04 | 470 | 802 | 103 | 0 |
| t05 | 443 | 675 | 133 | 1 |
| t06 | 9 | 48 | 0 | 2 |
| t12 | 0 | 0 | 19 | 0 |
| t13 | 0 | 0 | 19 | 0 |
| t14 | 0 | 0 | 17 | 0 |
| t18 | 0 | 0 | 20 | 0 |

- **Subject-CVE matches (922):** all are AthenaBench RCM/VSP. None of our own test items shares its subject CVE with a train item, so there is no split leak across tasks.
- **Mention-only matches (1,647), lower precision:**
  - 1,029 from `athenabench_ckt` multiple-choice options, including distractors.
  - 356 from our t04/t05 test descriptions that cite an older CVE.
  - 61 from redsage, plus some NER texts.
  - With `--cve-scope subject` the step removes 1,178 instead of 2,883.
- **Recall against your counts:**
  - The 404 description matches with CTIBench/AthenaBench are all caught (302 by `cve_id`, 102 by `sentence_exact`).
  - Of the 160 descriptions identical to one of our test descriptions under another CVE ID, 136 are caught. The remaining 24 are under 12 words (Microsoft stock lines) and are not caught.
- **Report totals:** kept goes from 342,526 to 339,643, which equals the clean-file line count.

**Samples** (more in `run_share/samples.json` and `samples_m10.txt`):
- `t05_dev_CVE-2024-12444` → `athenabench_vsp_1133`: same CVE, identical WP Dispensary description.
- `t04_train_CVE-2024-13802` → `athenabench_vsp_0639`: same CVE, same Bandsintown description.
- `t04_train_CVE-2024-12097` → `athenabench_rcm_0100`: same CVE, description reworded by the CNA.
- `t04_train_CVE-2023-46953` → `ctibench_rcm_0331`: identical "SQL Injection vulnerability in ABO.CMS v.5.9.3…" (the CTIBench row has no CVE ID).
- `t04_train_CVE-2023-51727` → `ctibench_rcm_0320`: identical Skyworth CM5100 description.
- `t04_train_CVE-2025-24064` → `t04_test_CVE-2026-69989`: identical "Use after free in DNS Server allows an unauthorized attacker to execute code over a network."
- `t05_train_CVE-2025-29970` → `t04_test_CVE-2025-49677`: identical Microsoft Brokering File System description.
- `t14_train_relationship--5c89…` → `t18_test_G0030_seed42`: "Lotus Blossom has installed tools such as Sagerunex by writing them to the Windows registry."
- **Weak, `cve_id` mention:** `t04_train_CVE-2019-0001` → `athenabench_ckt_2613`, where the CVE is only a distractor in an unrelated Fuji Electric question.
- **Weak, 2 sentences:** `t06_train_CVE-2025-4703` → `t04_test_CVE-2025-7479`, a different CVE in the same PHPGurukul product sharing VulDB stock sentences. There are only 3 such items.

## Findings 2 to 5
- **2 (`TASKS` override):** `stage3_freeze.sbatch` refuses `TASKS` (:47-50). `check_splits` (:65) requires train, dev and test files for all 17 tasks before dedup.
- **3 (root and benchmark hashes):**
  - All three sbatch files take `ROOT` from `SLURM_SUBMIT_DIR`, fail if it is unset or not the repo root, and no longer accept a `ROOT` override (build :18, dedup :25, freeze :37).
  - `verify_manifest_sha256` (`dedup.py`:1487) stops on a mismatch, a missing entry, or entries that disagree. It runs before anything else in the freeze (:62) and in `stage3_dedup.sbatch` (:72).
  - The worktree's 31 benchmark files and the recheck copies both pass.
  - I checked the guards with `bash -n` and by running the early-exit cases (unset, `TASKS` set, wrong directory); each exits 1 before any Python.
- **4 (blocklist):** `make_attack_blocklist.py` now skips `train_exact*` rows (`removed_procedure_keys` :29, :39). The frozen run has 3 such t12 to t14 rows.
- **5 (report totals and reruns):** one shared helper, `apply_post_dedup_removals` (`dedup.py`:1529), used by both steps.
  - It recomputes `post_dedup_removed`, `total_removed` and `kept`, per file and in total, and re-renders the `.md` (line :991).
  - It runs every check before its first write, including that each clean file's line count equals `kept`.
  - It refuses to run twice in one directory. `stage3_answer_overlap.py` refuses at :81 and calls the helper at :123.

## Left undone
- **Hub upload:** `push_stage3_to_hub.py:496` uploads only `removed_ids.jsonl` and `answer_overlap.json`, so `core_overlap.json` will not be published.
- **Re-freeze needed:** the committed blocklist and the frozen data and Hub copies are stale. Phase A and phase B have to be rerun, and t12 to t14 and t18 counts will shift.
- **Docs:** the "Strict dedup" rule, the freeze procedure, the stage file and the worklog still need updating.
- **Venv path:** `PY` still points at the main checkout's venv.
- **Formatting noise:** `ruff format` rewrapped existing lines in `tests/test_dedup.py`.
- **Disk:** about 2.9 GB of experiment copies are under `outputs/stage3/review/dedupfix/`; I left them in place.

Files are in $PROJECT_DIR/workspace/CyberCTI-stage3:
- scripts/stage3_core_overlap.py (new)
- tests/test_core_overlap.py (new)
- src/cybercti/data/dedup.py
- scripts/stage3_answer_overlap.py
- scripts/make_attack_blocklist.py
- scripts/slurm/stage3_freeze.sbatch
- scripts/slurm/stage3_build.sbatch
- scripts/slurm/stage3_dedup.sbatch
- tests/test_dedup.py
- tests/test_answer_overlap.py
