# Stage 3 data record: generators, time split, deduplication and review

Material for report writing: how the Stage 3 training data was built, cleaned, deduplicated and checked, with counts and examples. Frozen at cutoff 2025-07-01 for the main base model (Gemma 4 26B-A4B, stated training cutoff January 2025). Everything here was measured on the final freeze (all builds at `d36a268`, clean tree) unless a section says otherwise.

Files in `docs/stage3_record/` (made by `scripts/stage3_process_record.py --seed 42`, except `reviews/`):

| File | What it holds |
| --- | --- |
| `counts_by_freeze.csv` | Built and kept items per task and split, and removals per reason, for the five freezes (first freeze, after each review round, final) |
| `dedup_removals_by_matched_file.csv` | Final freeze: removals per train/dev file, matched file and reason |
| `dedup_samples.md` | Final freeze: seeded examples of removed items, up to 2 per reason and task, with the matched item ID and the shared span |
| `nvd_cleaning_before_after.md` | Raw NVD descriptions next to the cleaned t04 to t06 prompt text, with counts per kind of change |
| `cleaning_samples.md` | t07 to t09 and t12 to t14 train prompts where ATT&CK IDs, tags or URLs were masked |
| `cisa_labels.csv`, `cisa_label_totals.json` | Licence label of each of the 178 CISA advisories at each step, and the final reason |
| `final_freeze/` | Final build report, dedup reports (quoted item text removed), core-overlap and answer-overlap reports |
| `reviews/` | The eight reviewer reports and four fix reports of the PR #4 review, verbatim |

The generated files do not copy test or benchmark text: dedup samples show the removed train item, the matched item's ID, and the span the two share (which is also in the train item). The review reports in `reviews/` are verbatim; they quote short public-source snippets (NVD, ATT&CK) and the gold labels of about 20 test items that the reviewers used as evidence.

## 1. Pipeline

1. **Sources** (`data/manifests/sources.yaml`): NVD CVE records (2002 to 2026), MITRE CWE, CAPEC and ATT&CK (STIX), CTID Mappings Explorer (CVE to ATT&CK), Microsoft Sentinel KQL rules, Splunk security content, Atomic Red Team, SigmaHQ (test only), CISA advisories (not used by any task yet). Every row carries its source licence in `meta.license`.
2. **Generators** (`src/cybercti/tasks/tNN.py`, each with a `GENERATOR_VERSION`): one deterministic function per task builds chat items (system prompt, user prompt, JSON gold answer, provenance in `meta`).
3. **Time split** (`GenContext.split_for(key, date)`): a dated record is test when its date is on or after the cutoff, otherwise dev for a stable 5% of record keys and train for the rest. Undated records (CWE, CAPEC) are test for a stable 10% of keys. The key names the source record, so one record is in one split for every task. The build rejects test items dated before the cutoff, train/dev items dated on or after it, and duplicate IDs, and refuses a dirty code tree.
4. **Answer-leak cleaning** in the generators (section 3).
5. **Deduplication** of train and dev against all 31 benchmark files and all our own test splits (section 4).
6. **Freeze** (`scripts/slurm/stage3_freeze.sbatch`, two phases with a commit between them, section 4.4), then upload to the private Hub repos (section 7).

| Task | Input to answer | Source |
| --- | --- | --- |
| t01 | CVE text to exploitation technique | CTID Mappings Explorer, NVD |
| t02 | CVE text to primary impact technique | CTID, NVD |
| t03 | CVE text and primary impact to secondary impact | CTID, NVD |
| t04 | CVE text to CWE set | NVD |
| t05 | CVE text to CVSS v3.1 vector | NVD |
| t06 | CVE text to CVSS v4.0 vector | NVD |
| t07 | Sentinel KQL rule to technique | Azure Sentinel |
| t08 | Splunk SPL detection to technique | Splunk security content |
| t09 | Atomic Red Team procedure to technique | Atomic Red Team |
| t12 | ATT&CK procedure example to technique | ATT&CK |
| t13 | Procedure example to tactic set | ATT&CK |
| t14 | Procedure example to mitigation set | ATT&CK |
| t15 | Group description and procedures (names hidden) to ranked groups | ATT&CK |
| t16 | CAPEC example to attack pattern | CAPEC (undated) |
| t17 | CAPEC example to CWE set | CAPEC, CWE (undated) |
| t18 | Dossier of numbered sentences to cited techniques | ATT&CK |
| t19 | Technique and log source to Sigma rule | Splunk/Sigma-style detections |

## 2. Final counts

Per task, final freeze. "Built" is train plus dev before dedup; removals are train/dev items.

| Task | Built train+dev | Train | Dev | Test | Removed n-gram/MinHash/exact | Removed subject CVE | Removed shared line/sentences | Removed t19 answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t01 | 449 | 346 | 15 | 118 | 39 | 49 | 0 | 0 |
| t02 | 564 | 458 | 17 | 117 | 41 | 48 | 0 | 0 |
| t03 | 231 | 176 | 8 | 44 | 22 | 25 | 0 | 0 |
| t04 | 219,047 | 160,381 | 8,357 | 122,254 | 48,924 | 1,262 | 123 | 0 |
| t05 | 162,427 | 106,398 | 5,514 | 117,406 | 49,240 | 1,118 | 157 | 0 |
| t06 | 8,673 | 6,148 | 317 | 42,609 | 2,149 | 57 | 2 | 0 |
| t07 | 1,424 | 1,213 | 67 | 576 | 144 | 0 | 0 | 0 |
| t08 | 1,722 | 1,516 | 78 | 443 | 128 | 0 | 0 | 0 |
| t09 | 1,566 | 1,446 | 73 | 384 | 47 | 0 | 0 | 0 |
| t12 | 15,093 | 14,059 | 728 | 2,439 | 267 | 0 | 39 | 0 |
| t13 | 15,061 | 14,031 | 727 | 2,438 | 264 | 0 | 39 | 0 |
| t14 | 10,351 | 9,619 | 505 | 1,745 | 193 | 0 | 34 | 0 |
| t15 | 430 | 423 | 5 | 258 | 2 | 0 | 0 | 0 |
| t16 | 340 | 305 | 32 | 39 | 3 | 0 | 0 | 0 |
| t17 | 293 | 264 | 26 | 31 | 3 | 0 | 0 | 0 |
| t18 | 178 | 151 | 26 | 20 | 1 | 0 | 0 | 0 |
| t19 | 381 | 364 | 15 | 53 | 0 | 0 | 0 | 2 |

Totals: 438,230 train/dev items built, 104,422 removed (23.8%), 333,808 kept (317,298 train, 16,510 dev); 290,974 test items. Removals by reason: 13-gram or MinHash 101,454, exact 10, duplicate inside train/dev 3, subject CVE 2,559, shared line or sentences 394, t19 answer 2.

Where the removed items matched (top files, all reasons): our own t04 test 43,653, t05 test 17,473, AthenaBench RCM 15,426, AthenaBench VSP 11,348, CTIBench RCM 9,106, t06 test 3,159, AthenaBench CKT 1,086, CTIConnect RCM 839, t01 test 655, t18 test 381, RedSage CTI 241, CTIBench ATE 177 (full table: `dedup_removals_by_matched_file.csv`). Most t04 and t05 removals are vendor boilerplate shared between older and newer CVEs of the same product ("... allows a remote attacker to ...").

## 3. Answer-leak cleaning

The prompt must not contain the answer. Each rule below was added or fixed after a review found the leak in frozen data.

- **t04 (CWE):** CWE IDs in any form ("CWE-79", "CWE_22:", "CWE‑502" with a Unicode hyphen, "CWE - 401", inside file names such as "Patch_CWE502_20260316.zip"), `cwe.mitre.org/data/definitions/N` links, and verbatim names of live CWE entries of two words or more (case-sensitive; plurals; with the old aliases such as "('Cross-site Scripting')"; names of three words or more also when glued to other words, as in "aServer-Side Request Forgery"). Gold labels use live CWE entries only (Weakness, Category or Grouping, not Deprecated or Obsolete). 25,968 of 160,381 final t04 train prompts differ from the raw description: 964 had a CWE ID, 11,936 lost words (mostly a CWE name), 131 had CVSS text, 12,937 changed only in spacing or punctuation.
- **t05, t06 (CVSS):** vectors with or without the `CVSS:x.y/` prefix and with spaces around slashes, scores ("CVSS v3.1 Base Score 9.8", "CVSS scoring is 5.3"), score and severity pairs ("(4.6, Medium)"), metric fragments in parentheses or backticks or alone ("as AT:P", "`AC:H`"), vendor phrasings ("ranked this 5.8 with vector"), and any remaining sentence that names a CVSS score. 132 t05 and 16 t06 train prompts had CVSS text in the raw description.
- **t07 to t09 (detections):** ATT&CK technique and tactic IDs in any form (`T1059.001`, `T1059_001`, `T1137005`, `T1137-001`, lowercase `t1547007` after a non-letter, glued to words as in `AtomicTestT1105.js`, checked against the ATT&CK catalog so tokens such as `Time_Event4722` stay), Sigma-style tags (`attack.t1059`), and `attack.mitre.org` URLs are replaced by `[TECHNIQUE_ID]`/`[TACTIC_ID]`. Technique names stay; items record `gold_name_in_text`, and eval reports the subset where it is false.
- **t12 to t14 (procedures):** ATT&CK IDs are removed when the text refers to ATT&CK. A procedure sentence shared by several relationships is one record; train and dev records drop relationships created on or after the cutoff, so a technique linked after the cutoff is not a train label.
- **t15, t18:** sentences that matched a benchmark or test item in the t12 to t14 dedup (305 sentences, `configs/attack_procedure_blocklist.json`) are left out of train and dev bundles and dossiers instead of dropping the whole item. t18 train/dev use only relationships in the same split.

A self-check of the final freeze found no CWE IDs, CWE URLs, CVSS metrics or ranked scores in t04 to t06 prompts, and no technique IDs in any form in t07 to t09 prompts.

## 4. Deduplication

Strict rule: a train or dev item that overlaps any benchmark or test item is removed. Four steps, all in `stage3_freeze.sbatch`.

### 4.1 N-gram, MinHash and exact match (`cybercti.data.dedup`)

Text is normalised (lowercase, tokenised). A train item is removed when its prompt equals an against item's (`exact`), when it shares one 13-gram with an against item after template removal, or when its MinHash Jaccard similarity is 0.8 or more (5-word shingles, 128 permutations, LSH 18 bands of 7 rows) (`ngram`). Template removal drops 13-grams found in more than 1% of an against file's items (prompt scaffolds). Duplicates inside train/dev are removed too (`train_exact`). Every benchmark file must match the sha256 in `datasets.yaml`, and a registered benchmark file that is missing stops the job.

### 4.2 Core overlap (`scripts/stage3_core_overlap.py`, added in the review)

Template removal lets some identical CVE descriptions through, so a second pass removes a train/dev item when:
- its subject CVE (its `source_id`, else its `CVE ID:` line) is any against item's subject or is named in its text (`cve_id`, 2,559 items: 2,169 matched first to a benchmark item, 390 to one of our test items); or
- it shares a non-boilerplate whole line or at least two non-boilerplate sentences with an against item (`sentence_exact`, 394 items).

Sentences need 12 words or more. A whole line counts from 12 words, or from 6 words when it is a labelled description line or plain words ending like a sentence; field lists, query fragments and ID lines do not count. A unit is boilerplate when it occurs in more than 3 distinct digit-masked lines, or in more than max(10, 0.1% of the file) items of one file (3 for short lines). The recall check (train items whose description line equals a test or benchmark line) finds 7 left in the final freeze, all t09 items with the Atomic Red Team stock line "This test is intended to be run on a domain Controller.", which is boilerplate by design.

### 4.3 t19 answer overlap (`scripts/stage3_answer_overlap.py`)

t19 gold Sigma rules sharing a 13-gram with a SigmaHQ test rule (t10/t11 benchmarks) are removed: 2 of 381.

### 4.4 Freeze in two phases

Phase A builds every task with the blocklist off, runs 4.1 and 4.2, and writes the blocklist from the t12 to t14 removals. The blocklist is committed. Phase B builds again at that commit (t15 and t18 now leave out blocklisted sentences) and runs 4.1 to 4.3. Frozen train/dev = `tasks/*.clean.jsonl`; test = `tasks/*_test.jsonl`. The clean files equal the built files minus `removed_ids.jsonl`, in order (checked).

### 4.5 Example cases (from `dedup_samples.md` and `removed_ids.jsonl`)

- `ngram`, t04: `t04_train_CVE-2025-21099` (Intel Graphics, uncontrolled search path) against `t04_test_CVE-2025-20099`: shared "software may allow an authenticated user to potentially enable escalation of privilege via local access."
- `sentence_exact`, t13 and t14: a procedure sentence that is also a line of a t18 test dossier, such as "Leviathan has obfuscated code using gzip compression." (`t18_test_G0065_seed42`).
- `sentence_exact`, t04 and t05: CVEs whose whole description is the same Microsoft title as a t01 test CVE ("Windows Ancillary Function Driver for WinSock Elevation of Privilege Vulnerability", `t01_test_CVE-2025-21418`).
- `cve_id`: `t01_dev_CVE-2017-5638` (Apache Struts) removed because AthenaBench CKT item 2740 names CVE-2017-5638.
- `answer_ngram`: two t19 gold rules close to SigmaHQ test rule `sigmahq_t10_0076`.

N-gram matching runs on normalised tokens, so the literal span shown in a sample can be shorter than 13 words.

## 5. Freeze history and the PR #4 review

Three rounds of reviewer agents: four in round 1 (two on generators, one on dedup and freeze, one on the Hub script, slices and CISA), then two in rounds 2 and 3 (generators; dedup, Hub script and CISA). Round 1 also used four fix agents. Each round's fixes were followed by a new freeze. Reports: `reviews/`.

| Round | Main findings | Fix |
| --- | --- | --- |
| 1 | t04 gold included deprecated CWE IDs; CWE names after punctuation and CVSS vectors with spaces stayed in prompts; glued technique IDs and ATT&CK URLs in t07 to t09; identical CVE descriptions passed the 13-gram dedup; t18 train used test-split relationships; CISA joint advisories labelled US government | live-CWE gold; cleaning rules; core-overlap step; same-split t18; CISA authorship rules |
| 2 | Unicode/spaced CWE IDs, plural CWE names, "(4.6, Medium)", sub-technique IDs without separator; post-cutoff techniques in merged t12 to t14 records; short identical description lines missed; missing benchmark file not detected; acknowledged contributors in CISA | each fixed; `record_before`; 6-word whole lines; manifest check |
| 3 | glued CWE names, CWE URLs, bare CVSS metrics, "ranked this N"; 6-word rule removed boilerplate lines; third-party Snort/YARA rules in CISA pages | each fixed; short lines must read as sentences with a tighter boilerplate limit; CISA rule |
| After 3 (decisions) | 24 identical short description lines missed by the round 3 rule; CISA pages relying on third-party information | labelled description lines count; conservative CISA rule |

Train items kept at each freeze (from `counts_by_freeze.csv`):

| Task | First freeze | Round 1 | Round 2 | Round 3 | Final |
| --- | ---: | ---: | ---: | ---: | ---: |
| t01 | 394 | 346 | 346 | 346 | 346 |
| t02 | 505 | 458 | 458 | 458 | 458 |
| t03 | 200 | 176 | 176 | 176 | 176 |
| t04 | 167,233 | 160,387 | 160,381 | 160,386 | 160,381 |
| t05 | 107,599 | 106,406 | 106,398 | 106,406 | 106,398 |
| t06 | 6,205 | 6,148 | 6,148 | 6,148 | 6,148 |
| t07 | 1,213 | 1,213 | 1,208 | 1,213 | 1,213 |
| t08 | 1,516 | 1,516 | 1,511 | 1,516 | 1,516 |
| t09 | 1,446 | 1,446 | 1,429 | 1,446 | 1,446 |
| t12 | 14,098 | 14,079 | 14,043 | 14,059 | 14,059 |
| t13 | 14,069 | 14,050 | 14,015 | 14,031 | 14,031 |
| t14 | 9,652 | 9,635 | 9,607 | 9,619 | 9,619 |
| t15 | 430 | 427 | 421 | 423 | 423 |
| t16 | 306 | 305 | 305 | 305 | 305 |
| t17 | 264 | 264 | 264 | 264 | 264 |
| t18 | 142 | 153 | 152 | 151 | 151 |
| t19 | 364 | 364 | 354 | 364 | 364 |
| Total | 325,636 | 317,373 | 317,216 | 317,311 | 317,298 |

The drop of 8,338 train items (2.6%) from the first freeze comes mostly from t04 (about 5,900 items whose only CWE labels are retired, 5,090 of them the obsolete category CWE-264, which is not remapped; see `docs/decisions.md`, "Stage 3 review decisions") and from the subject-CVE rule (about 2,600 items). The round 2 dip in t07 to t09 and t19 was the 6-word rule removing boilerplate lines, undone in round 3. t18 rose because train/dev dossiers now use same-split relationships only.

## 6. CISA advisories

Only advisories that US agencies wrote alone, with no outside input, are US government work and may be mirrored: no foreign or industry co-authors or acknowledged contributors, no third-party signatures or detection content, no information credited to a third party, no vendor text quoted word for word. Labels of the 178 advisories:

| Step | us_gov | joint_review_needed | third_party |
| --- | ---: | ---: | ---: |
| Original parse | 114 | 39 | 25 |
| Round 1 (co-sealer lists, foreign partners anywhere in the text) | 95 | 41 | 42 |
| Round 2 (acknowledged contributors, third-party signatures) | 84 | 37 | 57 |
| Round 3 (third-party Snort/YARA rules, detection content from others) | 81 | 37 | 60 |
| Final (third-party information, quoted vendor text) | 73 | 35 | 70 |

Per-advisory labels and reasons: `cisa_labels.csv`. No task uses CISA text yet; the labels decide which pages are mirrored on the Hub.

## 7. Hub

- `RISys-Lab/CyberCTI-Train` (private): `stage3/c2025-07-01/<task>/{train,dev}.parquet`, reports without quoted text, manifests, `NOTICE.md`, the raw sources (73 CISA pages). History squashed after the final upload: 34 Train entries in `datasets.yaml` are pinned to `10bce6d5`. A later commit (`637dc1cd`) only replaces the manifest copy with these pins.
- `RISys-Lab/CyberCTI-Benchmarks` (private): `benchmarks/<task>_test_c2025-07-01/test.parquet` (15 at `6805e32e`, t17 and t19 at `52aa608c`). Not squashed: it holds the Stage 1 pins.
- All 51 Stage 3 datasets were downloaded with the final pins into an empty directory and match the manifest and the local frozen files.
- Right after the squash the Hub still served the six earlier Train revisions to anyone with repo access and the full commit hash (checked: a CISA page removed in a later upload, and old parquet files, downloaded from `d0fbb125`; the same page is absent at `10bce6d5`). The CISA pages are small files stored in git, not large-file objects, so deleting the 46 unused large-file objects (old parquet and report versions) would not remove them. Making the old revisions unreachable needs a garbage-collection request to Hugging Face support or deleting and recreating the Train repo (then uploading 10bce6d5's files again and re-pinning). Both are the user's call. The repo is private, so only organisation members can reach them.

## 8. Known limits

- Dedup is one pass: rerunning 4.1 on the clean files flags more items (1.5% at the first freeze), because the 1% template threshold moves when items are removed.
- Every t01 to t03 test item is dated 2025-07-28 (one CTID release). t16 and t17 test sets are small and undated.
- t15 group descriptions are not time-held-out; procedure bundles are the main t15 score.
- Capped eval subsets for t04 to t06 (1,000 items each, seed 42): `configs/subsets/stage3_c2025-07-01_cap1000_seed42.json`, rebuilt from the final test files (t04 keeps 995 of its earlier 1,000 IDs).

## 9. Reproduce

```bash
PHASE=A CUTOFF=2025-07-01 sbatch scripts/slurm/stage3_freeze.sbatch
git add configs/attack_procedure_blocklist.json && git commit -m "..."
PHASE=B CUTOFF=2025-07-01 sbatch scripts/slurm/stage3_freeze.sbatch
srun --partition=prod --account=$SLURM_ACCOUNT python scripts/stage3_process_record.py --seed 42
```
