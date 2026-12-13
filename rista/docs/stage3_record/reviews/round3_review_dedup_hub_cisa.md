## PR #4 review round 3: findings

I found one HIGH and one MEDIUM problem. All the frozen-data checks passed.

**1. HIGH: three advisories labelled us_gov contain third-party content.** `push_stage3_to_hub.py:_cisa_allowed` mirrors every us_gov page, so these three would be mirrored too.
- **AA22-138B:** line 196 says "The following third-party Snort signature". Lines 206, 248, 282 and 318 say "The following third-party YARA rule" (Dingo J-spy, Godzilla, TomCat JSP, reverse SOCKS). Line 70 says "detection signatures from CISA as well as from trusted third parties".
- **AA20-031A:** line 189 says "The following Snort rules were provided in FireEye's blog post". Line 86 lists URIs taken from "detection content provided by https://github.com/Neo23x0/sigma/...". The page also uses logs from Tyler Hudak's blog.
- **AA19-122A:** line 78 says "CISA worked with security researchers from Onapsis Inc. ... to develop the following Snort signature". By comparison, AA20-195A ("SAP and Onapsis contributed") is already third_party.
- **Fix:** add these patterns to `_THIRD_PARTY_CONTENT_RE` (`fetch_cisa_advisories.py:652`), add tests, then relabel (us_gov drops to 81):
  - `\bthird[- ]party\s+(?:YARA|Snort|Sigma|signature|rule)`
  - `\bprovided\s+in\b[^.\n]*\b(?:blog|report)`
  - `detection\s+content\s+provided\s+by`
  - `worked\s+with\b[^.\n]*\bto\s+develop`

**2. LOW: us_gov pages that use third-party information without copying it.** These need a policy decision, or at least a note in the license reason or REPORT.md.
- AA22-047A cites "Based on technical information shared by Mandiant" four times.
- AA21-148A, AA21-291A, AA23-250A and AA25-022A cite "trusted third party" reporting or IOCs.
- AA20-014A quotes Microsoft text word for word.

**3. MEDIUM: the `--min-line-words 6` rule removes train items over boilerplate lines (40 of the 165 new removals).**
- **t09 (18):** stock Atomic Red Team lines: "Upon execution calc.exe will be launched", "This test is intended to be run on a domain Controller." and "gcloud config set project #{project_id}".
- **t19 (11):** 8 are removed over the field list "Event fields available: EventID, EventType, Image, TargetObject, Details, NewName, User". The other 3 fire on the line "Technique: T1021.003 (Distributed Component Object Model)" once its label is stripped.
- **t08 (6):** 4 are SPL fragments, such as "count min(_time) as firstTime max(_time) as lastTime". The other 2 share a "Detection name:" line and may be real overlaps.
- **t07 (5):** KQL fragments, such as "| project-reorder *, Tags, TrafficLightProtocolLevel, Url, Type".
- **Cause:** `stage3_core_overlap.py:136` builds a whole-line unit as `(ctx, ctx, True)`, so its masked form and its context are the same. Its distinct-line count is therefore always 1, and `--max-contexts` never filters a short line. The only guard left is the per-file cap of max(10, 0.1% of the file).
- **Fix:** for lines under `--min-words`:
  - require every token to be a plain word, which rejects lines with `|`, `=`, `(` or `#{`;
  - skip metadata labels (Technique, Event fields available, Log source);
  - apply a tighter per-file cap (about 3), except for `Description:` lines in t01–t06.

The rest of the change is the recall gain it was meant to be. `missed_short` went from 24 to 0, and `test_other_cve:caught_sentence_exact` from 160 to 184. Of the new removals, 17 t04/t05 items have the same description as t01_test_CVE-2025-21418 ("Windows Ancillary Function Driver for WinSock..."). Another 108 t12–t14 items share an ATT&CK procedure sentence with a t18_test group profile. Both sets are real overlaps.

**4. LOW: gaps in the CISA regexes; no advisory is affected today.**
- `(?:thank|acknowledge)\b` (lines 647 and 684) misses "thanks", "acknowledges" and "acknowledged".
- The author allowlist leaves out HHS, DOE, Treasury, CNMF and CGCYBER.
- No test covers "has provided the following" or "sourced from a blog".

**5. LOW: stage 3 hashes in `data/manifests/datasets.yaml` are stale (outside the diff).** I sampled 4 entries for 2025-07-01 (t01_train, t19_train, t15_train and t18_dev clean files), and none matches the new freeze. Re-register before the push.

### Checks that passed
- **Clean files:** each clean file equals its built file minus `removed_ids.jsonl`, line for line and in order, for all 29 files (438,227 checked, 104,512 removed, 333,715 kept). No row is duplicated and no row names a test file.
- **Removal reasons:** ngram 101,453 + exact 10 = 101,463 (`against_removed`). There are 3 train_exact. The post-dedup total of 3,046 is cve_id 2,559 + sentence_exact 485 + answer_ngram 2. These match `contamination_report.json` totals, its `post_dedup_steps`, and the counts in `core_overlap.json` and `answer_overlap.json`.
- **Subject CVEs:** the clean train/dev files have 187,129 subject CVEs. None is the subject of, or is named in, any test or benchmark item. No t01–t06 item lacks a subject.
- **CISA text in tasks:** no task's `meta.source` is CISA, so this check passes only because nothing uses CISA text yet.
- **CISA labels:** `advisories.jsonl` agrees with the current code (0 of 178 stale), and the 84/37/57 split matches `sources.yaml`.
- **Third-party false positives:** none. All 15 advisories relabelled since round 1 name industry, ISAC or foreign contributors, or non-US YARA authors. AA20-302A's "NCSC" rules are the UK NCSC's anchor_dns rules. "CISA Code & Media Analysis" never triggers a label on its own.
- **Build report:** all 17 tasks show `ccd2784` with `git_dirty: false`, and the build sha256 values match the files.
- **Blocklist:** 324 sentences and 329 relationship IDs, made at `3ab209c` with a clean tree. Its `removed_ids_sha256` matches pass1, and every phase B t12–t14 key is in it. Pass1 and phase B outputs differ only in t15/t18 train and dev.
- **Manifest check and tests:** `verify_manifest_sha256` matched 31 of 31 benchmark files. The three test files pass (36 tests). The push script's card text and docstring are fine.

The review scripts and their outputs are in `$PROJECT_DIR/workspace/CyberCTI-stage3/outputs/stage3/review/r3/`.
