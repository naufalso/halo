# Stage 3: Data collection and task generators

## Plan

Days: Thu Dec 3 to Sat Dec 5. Freeze moved to the end of Sat Dec 5 (UTC+4) by the user.

Output: Sources with licenses; deterministic generators for all 19 tasks; time split; dedup; data frozen Saturday.

Approved Dec 5: a serial foundation step (this file's contract, `configs/data.yaml`, `cybercti.data.build`), the source fetch job, then parallel workers in their own worktrees on /dpc (Claude and agy only), with the Stage 3 session as integrator.

### Work split

| Worker | Agent | Scope | Files it owns |
| --- | --- | --- | --- |
| W1 | Claude | t12, t13, t14, t15 (ATT&CK), t16, t17 (CAPEC, CWE) | `src/cybercti/tasks/t12.py` to `t17.py`, `tests/test_t12_t17.py` |
| W2 | Claude | t01 to t06 (NVD, CTID, KEV) | `src/cybercti/tasks/t01.py` to `t06.py`, `src/cybercti/data/nvd.py`, `tests/test_t01_t06.py` |
| W3 | agy | t07, t08, t09 (Sentinel, Splunk, Atomic Red Team); t10 and t11 recheck at the final cutoff | `src/cybercti/tasks/t07.py` to `t09.py`, `src/cybercti/data/detections.py`, `tests/test_t07_t09.py` |
| W4 | agy | Dedup (exact, 13-gram, MinHash) and the contamination report | `src/cybercti/data/dedup.py`, `tests/test_dedup.py` |
| W5 | Claude | t19 (splunk/attack_data logs, attack and normal events) | `src/cybercti/tasks/t19.py`, `src/cybercti/data/attack_data.py`, `tests/test_t19.py` |
| W6 | agy | CISA advisories through Firecrawl and Tavily (raw text and license record only) | `scripts/fetch_cisa_advisories.py`, `scripts/slurm/stage3_fetch_cisa.sbatch` |

The integrator alone edits `configs/`, `src/cybercti/tasks/__init__.py`, `src/cybercti/data/config.py`, `src/cybercti/data/build.py`, `data/manifests/`, `docs/` and `pyproject.toml`. Workers report the facts those files need (source URL, license, commit, counts) in their final report.

### Generator contract

- A task `tNN` lives in `src/cybercti/tasks/tNN.py` and defines `GENERATOR_VERSION` and `generate(ctx: GenContext) -> list[Item]` returning items for every split the task allows. `python -m cybercti.data.build --tasks tNN` finds it by name, checks every item with `validate_item` and the cutoff rule, and writes `<task>_<split>.jsonl` plus `build_report.json`. `t18.py` is the reference.
- Splits come only from `ctx.split_for(key, date)`. `key` names the source record (CVE ID, rule path, ATT&CK relationship ID, CAPEC ID), so every item built from one record lands in one split, across tasks too. `date` is the day the input and the gold label were both public (the later of the two), as `YYYY-MM-DD`; `None` only when the source has no date. Dated records on or after `cutoff_date` are test.
- The cutoff is a setting (`configs/data.yaml`, `--cutoff`), provisional at 2025-07-01 until D1. Never hard-code it.
- Determinism: same `ctx`, same items in the same order. Sort inputs, seed every RNG from `ctx.seed` and the task ID, no set or dict-order dependence on unsorted data, no network, no clock.
- `meta`: `source` (the `sources.yaml` name), `source_id`, `date`, `license`, `generator_version`, `train_ok` (False for test items and for any source not cleared for training), `extra=ctx.meta_extra(...)` plus scorer context.
- Prompts: a system message and a user message that states the reply JSON format from docs/02. Remove anything that gives the answer away: technique IDs, tactic names or MITRE tags inside rule text, file names or titles that carry the ID, CWE IDs in CVE text when the task asks for the CWE.
- Answers: `canonical_answer_json`, in the form the task's scorer in `src/cybercti/scoring/scorers.py` reads, including alternative valid answers where the scorer supports them.
- Data paths: `ctx.catalog_dir` and `ctx.source_dir(name)`. Worker worktrees set `CYBERCTI_RAW_DIR=$PROJECT_DIR/workspace/CyberCTI-stage3/data/raw`.
- Every Python command runs through Slurm (`srun --partition=prod --account=$SLURM_ACCOUNT`), never on the login node.

### Fetched sources (job 1844020, Dec 5)

Under `data/raw/sources/<name>/` with `FETCH.txt` (URL, commit, fetch time, size): `nvd`, `cisa_kev`, `ctid_mappings_explorer`, `ctid_attack_to_cve`, `azure_sentinel`, `splunk_security_content`, `atomic_red_team`, `splunk_attack_data` (descriptors only; logs are LFS pointers). Catalogs and benchmarks copied from the root checkout into `data/raw/catalogs`, `data/raw/benchmarks` and `data/processed/benchmarks`. Licenses are checked before each enters `sources.yaml`.

### Decisions 1 to 6 (approved by the user Dec 5; recorded in docs/decisions.md, "Stage 3 data rules")

1. Technique names stay in t07 to t09 and t12 to t14 prompts; IDs, ATT&CK tags and URLs are removed; items carry `gold_name_in_text`. Masking names removed real evidence (a DNS rule became "Excessive [REDACTED] Failures"), and an analyst sees names too. Eval reports the subset with `gold_name_in_text: false` next to the full score.
2. Keep the ATT&CK sentence blocklist, made per cutoff by the freeze job and refused at any other cutoff. Without it dedup drops 43% of t18 and 14% of t15 train for one shared sentence each; with it the same sentences are still kept out of training.
3. Keep t15 descriptions dated by `modified`, so none reach train. They stay test at every cutoff in the sweep, which shows the date does not hold them out: older versions of these descriptions are public and likely in pretraining. Report them as a separate subset, labelled not time-held-out, and use procedure bundles as the main t15 test score.
4. Keep the shared key (Splunk detection `id`) for t08 and t19, so a detection is in one split for both tasks.
5. Keep the strict docs/06 dedup rule, including for answers of test-only rule sources: any shared 13-gram after template removal removes a train or dev item. t04 and t05 keep 167k and 108k train items, more than training will use. The freeze job applies the rule to t19 gold rules against SigmaHQ (`scripts/stage3_answer_overlap.py`).
6. CISA advisories stay `train_ok: false` as a source. Only advisories authored by CISA or another US agency alone (US government work) may be used later, decided per item; joint advisories with foreign partners and third-party pages are not used. No Stage 3 generator reads them, so the freeze is not affected.

D1 (user, Dec 5): Gemma 4 26B-A4B is the main base model (stated training cutoff January 2025), so the freeze at 2025-07-01 stands. Muse Glimmer and Nemotron 3.5 Lightning are backups; a backup that is trained gets its own freeze at 2026-02-01 or 2026-06-01 before its test scores count, and at those cutoffs t01 to t03 have no dated test items.

### Freeze procedure

`scripts/slurm/stage3_freeze.sbatch`, one cutoff at a time, into `data/processed/stage3/<cutoff>/`:
1. `PHASE=A CUTOFF=<date>`: build with the blocklist off, dedup, core-overlap step (`scripts/stage3_core_overlap.py`), write `configs/attack_procedure_blocklist.json` for that cutoff.
2. Commit the blocklist.
3. `PHASE=B CUTOFF=<date>`: build at the clean commit, dedup with `--write-clean`, core-overlap step, answer-overlap step. Frozen train/dev = `tasks/*.clean.jsonl`, test = `tasks/*_test.jsonl`.
4. `scripts/push_stage3_to_hub.py --cutoff <date>` (after user approval): train/dev to `RISys-Lab/CyberCTI-Train`, test to `RISys-Lab/CyberCTI-Benchmarks`, add-only; it registers the datasets in `datasets.yaml` and the raw files in `hub_stage3.yaml`. `--update` replaces the datasets of that cutoff whose bytes changed.

## Status

Done Dec 5, frozen at cutoff 2025-07-01, then fixed and frozen again in three review rounds on PR #4 and once more for the review decisions (worklog, Dec 5 14:30, 15:20, 16:40 and 18:40). The process record for report writing (counts per freeze, dedup and cleaning samples, CISA labels, reviewer reports) is `docs/stage3-data-record.md` with `docs/stage3_record/`.

- **Frozen data, train/dev/test after dedup:** t01 346/15/118, t02 458/17/117, t03 176/8/44, t04 160381/8357/122254, t05 106398/5514/117406, t06 6148/317/42609, t07 1213/67/576, t08 1516/78/443, t09 1446/73/384, t12 14059/728/2439, t13 14031/727/2438, t14 9619/505/1745, t15 423/5/258, t16 305/32/39, t17 264/26/31, t18 151/26/20, t19 364/15/53. Dedup removed 104,422 of 438,230 train/dev items: 101,467 in the 13-gram/MinHash/exact step (mostly vendor boilerplate shared with our own test CVEs, and overlap with CTIBench and AthenaBench RCM/VSP), 2,559 whose subject CVE is in a test or benchmark item, 394 that share a whole line or two distinctive sentences with one, and 2 t19 items whose gold rule shares a 13-gram with SigmaHQ. Before the review the train total was 325,636; it is now 317,298 (t04 lost about 5,900 items whose only CWE labels are retired, 5,090 of them CWE-264).
- **Builds:** every task from d36a268; every build report has `git_dirty: false`. Blocklist (305 sentences) made at b5fe7a5.
- **Hub (private):** `RISys-Lab/CyberCTI-Train` holds `stage3/c2025-07-01/<task>/{train,dev}.parquet`, reports without quoted text, manifests, `NOTICE.md` (per-source licences and the MITRE licence texts) and `raw/` (sources without `.git`, the 73 CISA us_gov advisories only, date caches, licence files). Its history was squashed after the final upload; the 34 Train entries are pinned to 10bce6d5 (a later commit 637dc1cd only refreshes the manifest copy). `RISys-Lab/CyberCTI-Benchmarks` holds `benchmarks/<task>_test_c2025-07-01/test.parquet` (6805e32e; t17 and t19 test at 52aa608c). 51 entries in `datasets.yaml`; raw hashes in `hub_stage3.yaml`. All 51 were downloaded with the final pins into an empty directory and matched. Right after the squash the Hub still served the earlier Train revisions, CISA pages included, to anyone with repo access and the full hash; only a garbage-collection request to Hugging Face support or a recreated repo removes them (deleting the 46 unused large-file objects would not, since the pages are small git files).
- **Fetching:** `python -m cybercti.hub pull --names <dataset>` fetches Stage 3 datasets from either repo; `--stage3-raw [--stage3-only raw/sources/nvd/]` fetches the Stage 3 raw files (checked Dec 5 in an empty directory).
- **Licences:** every row's `meta.license` names its source licence; all are on the allowed list in docs/decisions.md ("Third-party training data"). ATT&CK rows say MITRE ATT&CK Terms of Use (Apache-2.0 was a Stage 1 mistake; the frozen Stage 1 `t18_test` keeps its bytes with a note). CISA: 73 of 178 advisories are US government work with no outside input; 35 are joint with foreign agencies and 70 hold third-party content, contributions or information.
- **Eval support:** `python -m cybercti.eval.slices` scores the `gold_name_in_text` slices (t07 to t09, t12 to t14) and the t15 `kind` slices (descriptions are not time-held-out; procedure bundles are the main t15 score). Capped eval subsets for t04 to t06 (1,000 items each, seed 42, made with `cybercti.eval.subsets build` from the final test files): `configs/subsets/stage3_c2025-07-01_cap1000_seed42.json`.
- **Known limits:** dedup is one pass: rerunning it on the clean files flags more items (1.5% at the first freeze, mostly t04 and t05, shared vendor boilerplate) because the 1% template threshold moves when items are removed (worklog 12:45); 7 t09 train items keep the Atomic Red Team stock line "This test is intended to be run on a domain Controller.", which two t09 test items also have (boilerplate by design); every t01 to t03 test item is dated 2025-07-28 (one CTID release); t16 and t17 test sets are small and undated; 16% of t15 items name software only that group uses; 3 ATT&CK aliases map to two groups, so the attribution scorer credits either; no task uses the CISA advisories yet.
- **Workers:** W1 to W6 merged; their worktrees are removed and their branches remain until this branch merges. Worker reports are in `outputs/stage3/worker_reports/` (gitignored).
- **Open:** user review and merge of PR #4. Merge before any Stage 1 push from the root checkout, which would delete the Stage 3 test files; after the merge, one Stage 1 push updates the Benchmarks README and licence file. User decision: ask Hugging Face support to garbage-collect the old Train revisions, or delete and recreate the Train repo, so the earlier CISA pages and pre-review data cannot be fetched by hash. Licence review of the joint CISA advisories only when a task uses them. t10 and t11 recheck and a new freeze only if a backup model is trained.

## Log

- Dec 5: foundation, fetch, workers, build, dedup, freeze and upload (see docs/worklog.md).
