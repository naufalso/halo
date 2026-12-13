## Round-2 generator review of PR #4 (branch `stage3-data-generators`, freeze `data/processed/stage3/2025-07-01`)

The round-1 fixes are correct and none of them caused a regression. I found nothing significant. Two fixes are incomplete and leave the gold answer in a handful of prompts (9 t04 test items, 1 t09 test item, 3 t09 train items). There are also three smaller pre-existing problems. All counts below come from the new freeze: train and dev from `*.clean.jsonl`, test from `*_test.jsonl`. Every Python run went through `srun`. Scripts and outputs are in `outputs/stage3/review/r2/` (`scan1.py` to `scan5.py`, `out*.txt`, `t04_deletions.txt`).

### Findings

**1. t04: CWE IDs written with other separators stay in the prompt. Incomplete fix. High by your rubric, 9 of 122,254 test items.**
- `src/cybercti/data/nvd.py:115`: `_CWE_ID_TEXT_RE` only accepts `[-_ ]?` between "CWE" and the number. It misses the non-breaking hyphen U+2011 and spaces around a hyphen. I confirmed this by calling `cwe_stripper(ctx).clean` directly: `"CWE‑502: vulnerability exists…"`, `"CWE- 416:"` and `"CWE - 401: Failure…"` all come back unchanged.
- Test split: 11 prompts keep a CWE ID and 9 of them hold the gold ID. Examples: `t04_test_CVE-2025-11739` (gold CWE-502, text "CWE‑502: vulnerability exists"), `CVE-2025-53700` (CWE-922), `CVE-2026-1226` (CWE-94), `CVE-2026-119055` ("CWE- 416:"), `CVE-2025-52578` ("(CWE- 335)").
- Train: 4 items keep non-gold IDs, for example `CVE-2018-1000808` "CWE - 401:" and `CVE-2024-4228` "CWE - 200 -, CWE - 522 -". Dev: 0.
- Fix: `(?<![A-Za-z])CWE\s*[-_‐‑–— ]?\s*\d+(?!\d)\s*:?`

**2. t09: sub-technique IDs with no separator (or a hyphen) are not masked, and the leak test has the same blind spot. Incomplete fix. High by your rubric for 1 test item and 3 train items.**
- `src/cybercti/data/detections.py:37` and `:43`: both `_TECH_ID_RE` and `_GLUED_TECH_ID_RE` require `[._]` before the 3-digit number, and the glued pattern only matches a capital T. I confirmed with `mask_ids_and_urls(…, known_ids)`: `T1137005_hidden_rule_create.ps1`, `/tmp/t1547007_loginwindow-backup.plist` and `/tmp/ T1222002` are returned unchanged, and `T1137-001_Flag1.txt` becomes `[TECHNIQUE_ID]-001_Flag1.txt`.
- Exact gold in the prompt:
  - `t09_test_cb814cf8…` (T1137.005)
  - `t09_train_973631cf…` and `t09_train_da40b5fe…` (T1222.002)
  - `t09_train_766b6c3c…` (T1547.007)
- `t09_train_940db09e…` (gold T1137.001) keeps "-001" after the masked parent ID.
- t07 and t08: 0 cases.
- `tests/test_t07_t09.py:27`: `_LEAK_ID_RE` uses the same `[._]` forms, so the leak test cannot catch any of this.
- Fix: make the glued pattern `(?<!\d)T\d{4}(?:[._-]?\d{3})?(?!\d)` with `re.I`, keep the catalog check, and add the same forms to `_LEAK_ID_RE`.

**3. t05: a CVSS score survives when the text says "CVSS v3.1 vector". Pre-existing (t05 text is identical to the old freeze). Low, 6 test items.**
- `nvd.py:88-95`: `_CVSS_SCORE_RE` reads "Estimated CVSS v3.1" as "CVSS v" followed by the score "3.1" and deletes it.
- After that, `_CVSS_LABEL_RE` and the sentence-drop step no longer see the word "CVSS", so "(4.6, Medium)" stays.
- Confirmed with `strip_cvss`: the raw sentence for CVE-2026-6683 becomes "…(Divide By Zero). vector: (4.6, Medium). …". The same pattern appears in CVE-2026-6682, -6684 and -6687/-6688.
- Fix: let `_CVSS_VECTOR_RE` also consume a directly following `\(\s*\d{1,2}\.\d\s*,\s*(?:critical|high|medium|low|none)\s*\)`, or stop `_CVSS_VER` from taking a bare `v` followed by a score.

**4. t04: CWE names in plural form or with a bracket glued on stay in the prompt. Incomplete fix. Low: 3 test and 6 train items keep the exact gold name.**
- `nvd.py:224`: the pattern requires `(?![\w-])` right after the name, so plurals don't match. Examples: "Improper Access Controls", "Insertion of Sensitive Information into Log Files", "(Untrusted Search Paths)".
- `nvd.py:229` (`find_names`): a token like `SSRF(Server-Side` never yields "Server-Side" as a first word, so that name is never tried.
- Cases glued to a letter ("Overflowvulnerability", "aServer-Side") are typos in the source text and not worth chasing.
- Fix: add `(?:s|es)?` before the right boundary, and also split tokens on "(" in `find_names`.

**5. t12: one record can mix relationships from before and after the cutoff. Pre-existing. Low now, would grow at an earlier cutoff.**
- `src/cybercti/tasks/_attack_items.py:202-226`: a merged record takes the date of its first relationship, but takes techniques from all of them.
- `t12_train_relationship--78dd8fdb…` lists `valid_techniques` T1684.001 from a relationship created 2026-04-22.
- `t12_dev_relationship--f0690af9…` lists T1686.002 from one created 2025-09-22. The t13 copy of that record does not carry it.
- t18 is not affected: it only uses the pre-cutoff target.
- Fix: for train and dev records, drop relationships with `created >= cutoff` from `technique_ids` and `rel_ids`.

### Checked and clean
- **t04 gold filter:** in every split, gold is a subset of `nvd_cwes_raw`, every gold ID is usable, and no usable ID was dropped. Dropped IDs are only Grouping-Obsolete, Weakness-Deprecated, Grouping-Deprecated, View (2) and CWE-701 (not in the catalog).
  - Items lost against the old freeze: 5,732 train, 290 dev, 445 test, all because no usable ID was left (mainly CWE-264, -613, -16, -17).
  - The exception is 16 CWE-840 items (14 train, 2 dev). They fall under `MIN_WORDS` once "Business Logic Errors" is stripped; I confirmed this for all 16.
- **t04 over-masking:** I listed every edit between the old and new freeze (101 distinct, 180 items). All are CWE names, empty quote pairs, `CWE502` inside a file name, or the spaced CVSS tail. No ordinary text was removed.
- **t05 and t06:** no vector fragments or `CVSS:` prefixes are left. The spaced-vector fix changed only `t06_test` CVE-2026-7888.
- **t01 to t03:** there are only two Mappings Explorer sets (dated 2024-09-10 and 2025-07-28). No test CVE is in attack_to_cve, and none shares a same-type technique or parent with the older set. Test sizes are 118, 117 and 44 (old freeze 119, 118, 45).
- **t07 to t09:** apart from finding 2, there are no tags or attack.mitre.org links left.
  - All 40 glued masks (all in t09) are real IDs inside file or variable names, with no false positives. `Time_Event4722` and the Splunk field `mitre_attack.mitre_tactic_id` are kept.
  - In t09, 8 train items flipped `gold_name_in_text` from false to true. All are T1059.001 because the Executor line names PowerShell, which is what the fix intended.
- **t12 "Tool"/"At":** 105 items flipped from true to false (87 train, 4 dev, 14 test), all T1588.002 "Tool". No item still lists Tool or At in `gold_names_found`.
- **t15:** the only alias left in prompts is "Cobalt" inside "Cobalt Strike", which is a protected tool name. All 3,669 record keys in train and dev bundles are in the bundle's split, and none was removed by dedup or is on the blocklist.
- **t16 and t17:** 2 shared examples had owners in different splits (CAPEC-76/139 and CAPEC-509/652); both now go to test. No prompt body appears in two splits for t12, t13, t14, t16 or t17.
- **t18:** every train and dev sentence maps to a relationship whose t12 to t14 record is in the same split. None comes from a record removed by dedup, and no sentence is shared between t18 splits.
- **Determinism:** I regenerated t12 and t15 to t18 in-process under PYTHONHASHSEED 1 and 777. Both runs match the frozen raw files item for item (id, split, prompt, answer).

### Not checked
- I did not regenerate t01 to t09. t07 to t09 write a git-date cache when run, and t04 and t05 are large.
- I did not check whether the new CTID, t18 and t04 tests would fail on the pre-fix code (`c62ffd7`).

Outside scope, but relevant to D10: 4,437 t05 test prompts still contain "Chromium security severity: …", and many VulDB descriptions say "rated as critical". These are vendor ratings, not CVSS strings.
