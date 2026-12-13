## PR #4 review: Hub, push, slices and CISA scope

I found one high finding: joint and third-party CISA advisories have been uploaded to the training repo. I also found one medium bug that will block the next cutoff's upload, and four low items. The other code in scope checked out.

### 1. HIGH: CISA classifier marks joint and third-party advisories `us_gov`, and they are on `RISys-Lab/CyberCTI-Train`
**Where:** `scripts/fetch_cisa_advisories.py:1024-1097` (`_agency_scan_region`, `parse_co_authoring_agencies`, `classify_license`). The upload filter at `scripts/push_stage3_to_hub.py:105-114` trusts `license_note == "us_gov"`.

**Evidence:** I ran HEAD's `parse_co_authoring_agencies` and `classify_license` on the raw markdown with `srun --partition=prod`. All of the advisories below come out `us_gov`, and all are listed as `.md` files in the last upload's `raw_files` in `hub_stage3.yaml`. Their rows are also in the filtered `advisories.jsonl` that was uploaded. Treat the counts as a lower bound; I only checked the suspicious ones.

- **Clear, foreign government co-authors (8):**
  - AA18-284A and AA20-245A: "cyber security authorities of five nations: Australia, Canada, New Zealand, the United Kingdom, and the United States".
  - AA22-137A: coauthored with Canada, New Zealand, the Netherlands and the UK.
  - AA23-040A: authored with ROK NIS and ROK DSA.
  - AA25-141A, AA25-239A, AA26-194A, AA26-204A: explicit lists of authoring and co-sealing agencies (NCSC-UK, BND, NÚKIB, ASD's ACSC, MIVD and others).
- **Clear, non-government co-author (1):** AA22-249A, where FBI, CISA and MS-ISAC "are releasing this joint CSA".
- **Borderline, private or ISAC contributors (9):** "X contributed to this advisory" in AA20-195A (SAP, Onapsis), AA20-198A (Palo Alto, IBM), AA23-061A, AA23-131A (MS-ISAC), AA23-193A (Microsoft), AA23-201A (Mandiant, Shadowserver), AA24-016A (Amazon), AA25-071A (MS-ISAC, ConnectWise), AA25-141B.

**Causes, from the outputs (I did not step through each regex):**
- The authorship lists start after the 3,500-character header window (offset 3,685 to 5,718 in AA26-194A, AA25-141A, AA25-239A and AA26-204A).
- `_COAUTHOR_LINE_RE` (lines 639-644) does not match "authoring and co-sealing agencies", "authors and co-sealers", "releasing this joint CSA" or "contributed to this".
- No agency rule matches bare country names in "authorities of ... Canada, New Zealand ...".
- The ROK rule (line 295) needs "Korea" after "NIS" on the same line, and the text puts it before.
- The joint-header fallback (lines 1088-1095) only fires when no other agency matched (`len(agencies) == 1`), so any FBI or NSA match disables it. It also misses "joint advisory" and "joint CSA".

**Docs this contradicts:** `data/README.md:32`, the stage file at line 65 ("CISA us_gov advisories only"), `decisions.md:162` ("not used or uploaded"), and the `sources.yaml` `cisa_advisories` count "us_gov (114)".

**Smallest fix:**
- Scan the whole trimmed body for authorship or co-sealer blocks.
- Count any non-US entity in those blocks, by name or country, as joint.
- Drop the `len(agencies) == 1` condition.
- Classify "contributed to this" lines as `third_party`.
- Then regenerate `advisories.jsonl`, delete those files from the Train repo, and update `hub_stage3.yaml` and the counts. The push script is add-only and cannot delete, and the files stay in the repo history unless it is squashed.

### 2. MEDIUM: a second cutoff cannot be uploaded as documented, and `--update` would break the first cutoff's card
**Where:** `scripts/push_stage3_to_hub.py:481-497`, and `_card` at lines 178-190.
- `README.md`, `NOTICE.md` and `raw/...` are shared paths that are not tied to a cutoff. Without `--update`, any new cutoff (for example the planned Muse 2026-02-01 freeze from D1) clashes and stops.
- With `--update`, the clash filter lets those paths through. The card is then rebuilt from the new cutoff's entries only, so the `*_c2025-07-01` configs disappear from the README at HEAD, and `NOTICE.md` is overwritten.
- `--dry-run` returns at line 472, before the clash check, so it cannot catch this.
- This contradicts the docstring at line 5 ("Nothing ... deleted or overwritten") and "only adds" in `data/README.md` and the stage file at line 57.

**Fix:** build the card from every Train-repo entry in `datasets.yaml`, across all cutoffs, and allow README, NOTICE and `raw/` replacement explicitly for a new cutoff. Run the clash check before the dry-run exit.

### 3. LOW/MEDIUM: train and dev clean files are not verified before upload
**Where:** `scripts/push_stage3_to_hub.py:340-353`.
- Only the test files are checked against `build_report.json`. The `*.clean.jsonl` files are checked against nothing, because the dedup report records no hashes for them.
- There is also no check that dedup ran on this build (`kept` against the row count, dedup `git_dirty`).
- Entries record the build's `git_commit`, but the clean files come from dedup and answer-overlap at another commit.
- **Failure case:** after a rebuild without rerunning dedup, stale clean files are uploaded under the new build's provenance.
- The docstring at line 18 claims "check every frozen JSONL against the build report".

**Fix:** have dedup and answer-overlap record each clean file's sha256 (or compare `kept` to the row count), and record the dedup commit.

### 4. LOW: revision d0fbb125 still holds quoted test text, and 24 entries pin it
The 24 `datasets.yaml` train/dev entries for t01-t09, t16, t17 and t19 pin `RISys-Lab/CyberCTI-Train` revision d0fbb125. The worklog says that revision still holds 10 quoted test and benchmark texts in the dedup reports. The stage file at line 65 says "reports without quoted text" with no caveat. Either squash the repo history, or state the caveat in the stage file.

### 5. LOW: the Stage 1 push protects Stage 3 files only under conditions
**Where:** `scripts/push_datasets_to_hub.py:212-213, 266-278`.
- `raw/sources` is skipped, and train/dev entries are written back unchanged.
- The 17 Stage 3 test entries have `hf_repo` = Benchmarks, so the Stage 1 push re-stages them. It needs their local JSONLs, or it fails safely with FileNotFoundError. It also rewrites their `hf_revision` and lists them in the "Stage 1 test sets" card.
- The stale-file deletes under `benchmarks/` have no flag guarding them. A Stage 1 push from a checkout whose `datasets.yaml` lacks the Stage 3 entries (for example `main` before this merges) deletes the Stage 3 test parquets at HEAD. The stage file's "Open" section notes this.

**Fix:** have `stale_repo_files` keep, or require a flag for, any `benchmarks/*_c<date>/` path. Also mention the local test-JSONL requirement in `data/README.md`.

### 6. LOW: `pull --stage3-raw` stops in a checkout that has the full CISA data
**Where:** `src/cybercti/hub.py` `pull_stage3_raw`.
- The Hub copy of `advisories.jsonl` holds only the `us_gov` rows, so a full local copy raises FileExistsError and the whole Stage 3 raw pull stops.
- `--force` silently replaces the full local metadata with the filtered file.
- The docstring says this; `data/README.md` does not.

### Checked and fine
- **Routing:** test parquets go only to the bench staging area and train/dev only to the Train repo. Split and `train_ok` are asserted per item.
- **Reports:** `strip_report_text` covers every quoted-text format in the current reports. `removed_ids.jsonl`, `answer_overlap.json` and `build_report.json` hold no item text.
- **`pull_stage3_raw`:** `_safe_target` blocks path traversal, and every download is checked against its sha256 before anything is written.
- **Manifest merge:** the merge at push line 524 neither drops nor duplicates entries.
- **`datasets.yaml`:** 82 entries (31 Stage 1, 51 Stage 3, no duplicate names). Revisions match `hub_stage3.yaml`. Per-task row counts match the stage file exactly. Train and dev total 342,526, which is the dedup `kept` of 342,528 minus the 2 t19 answer-overlap removals.
- **Docs:** the commands and flags in `data/README.md` and the stage file match the CLI.
- **Slices:** the per-item mean, then the per-slice mean, and the missing-item count are correct. `gold_name_in_text` is a boolean in the t07-t09 test files. `minerva_score` None is counted as 0, unlike the runner, but none of the slice tasks produces None.
