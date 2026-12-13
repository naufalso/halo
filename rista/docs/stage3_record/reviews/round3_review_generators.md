## PR #4 review, round 3: generator changes 87d34c9..ccd2784

I edited no tracked files. Scratch scripts and their outputs are in $PROJECT_DIR/workspace/CyberCTI-stage3/outputs/stage3/review/ (r3_scan, r3_overmask, r3_followup, r3_debug, each a .py with a .txt). The frozen data was built at ccd2784, and its generator versions match the code.

### Findings

**1. MEDIUM, existed before this diff: t04 misses CWE names glued to the next word.** File: nvd.py:236 (`(?<![\w-])`/`(?![\w-])`) and the tokenizer in find_names at :244. In all 4 items the gold name stays in the prompt:
- test: `CVE-2026-25580` "aServer-Side Request Forgery (SSRF)" (CWE-918) and `CVE-2026-32945` "Heap-based Buffer Overflowvulnerability" (CWE-122)
- train: `CVE-2021-20599` "Cleartext Transmission of Sensitive InformationCleartext…" and `CVE-2024-28016` "Improper Access Controlvulnerability"

Fix: allow a letter boundary for names of 3 or more words, or search with `name in text` without relying on the first token.

**2. MEDIUM, existed before this diff: CWE URLs leak the gold ID in t04.** `cwe.mitre.org/data/definitions/N` survives. It matches the gold CWE in 8 train items and 2 test items: `t04_test_CVE-2025-36854` (…/416.html, gold CWE-416) and `CVE-2025-36855` (…/126.html, gold CWE-126). Fix: mask cwe.mitre.org definition URLs in `CweNameStripper.clean`.

**3. LOW, an ordering bug in clean() (nvd.py:261-262).** The name search runs before `_tidy`. In `CVE-2018-1000115` (train) the raw text "(Network Amplification, CWE-406)" only becomes the catalog name "Insufficient Control of Network Message Volume (Network Amplification)" after `_tidy`, so the name stays. It is CWE-406, a child of the gold CWE-400. Fix: run `_tidy` after the ID removal and before `find_names`.

**4. MEDIUM, existed before this diff: bare CVSS metrics survive in t06 test.** `_CVSS_FRAGMENT_RE` (nvd.py:104) only matches metrics inside parentheses. These match the gold metric:
- `t06_test_CVE-2025-6376` and `-6377` "as AT:P" (gold AT:P)
- `CVE-2026-82190` "(`AC:H`)" (gold AC:H)
- `CVE-2026-82191` "`UI:R`/`UI:P`" (gold UI:P)

These do not match the gold: "UI:N" in 2026-82951 and 87790 (gold UI:R or UI:A), and "VVC:N/VI:H/VA:H" in t06 train `CVE-2024-43658`, which does match gold VI and VA. Fix: also strip metric tokens in backticks and standalone ones next to CVSS words.

**5. LOW, existed before this diff and not a regression: score remnants.**
- Concrete CMS "ranked this 5.8 with": 7 in t05 train, 1 in t06 train, 1 in t06 test (`CVE-2026-68527`, "rank of 5.9"). Old and new code leave these the same.
- "CVSS scoring is 5.3" (`t05_train_CVE-2021-22951`): `_CVSS_SCORE_WORDS_RE` (nvd.py:129) misses "scoring".
- "Severity: medium (5.8)" (`CVE-2025-27888`, train).

Fix: make it `scor(e|es|ing)`, and drop sentences with "(ranked|scored|gave) this … N".

### No issues found
- **CWE regex over-matching:** 18 matches are new over the old regex across 410k raw descriptions. All are real IDs ("CWE - 401", "CWE‑502", "[CWE- 613]"). No match has a number above 1500, so no years. Raw text has collapsed whitespace, so "CWE\n12" cannot occur. No CWE ID form is left.
- **Plural suffix:** 4 matches, all correct ("…Log Files", "Improper Access Controls", "Untrusted Search Paths").
- **strip_cvss reordering:** the 17 outputs that changed are correct: "(4.6, Medium)" is removed, and "CVSS v3.1 vector" no longer leaves "vector". One diff, CVE-2022-39213 (go-cvss), I did not inspect in full; its tail is unchanged. No "(score, severity)" pairs remain. The "Chromium security severity" labels are a vendor rating, not CVSS.
- **t07-t09:** 0 known technique IDs in any form (glued, no separator, hyphen, lowercase) in prompts, checked against all 706 catalog techniques. 0 leftover `[TECHNIQUE_ID][._-]NNN`. 0 attack.mitre.org links or attack.t tags. The 39 glued masks in t09 (AtomicTest…js, $myT…, …CompatDatabase.sdb) are all real IDs, so nothing is over-masked. t07/t08 have none.
- **t12-t14 train/dev:** 0 relationship_ids created on or after 2025-07-01. There are 3 records with mixed dates (the APT38 715428e2, Star Blizzard 78dd8fdb and Grandoreiro f0690af9 relationships). Each now has only its first, pre-cutoff relationship, with `valid_techniques=[]`. Key, raw text and source fields come from that first relationship and stay consistent. Each record has one source.
- **t15:** it does not need `record_before`. One train bundle uses the Star Blizzard record, but t15 reads only `rec.raw` and the group (same G1033), and uses `rel_ids` only for the blocklist.
- **t18:** it does not need it either; train/dev already filter `created < cutoff`. The APT38 sentence is in t18_test.jsonl, but dedup removed its t12-t14 train items (they are absent from *.clean.jsonl). The post-cutoff twin relationships appear in no file.
- **Split leakage:** 0 identical user prompts between test and train/dev in t04-t09 and t12-t14.
- **Version bumps:** every task that uses the changed code was bumped (t01-t09, t12-t14).
