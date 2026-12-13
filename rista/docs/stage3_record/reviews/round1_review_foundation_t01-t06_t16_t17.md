## PR #4 Stage 3 review: data foundation, t01–t06, t16, t17 and catalogs

**Overall:** I found no split leakage or non-determinism in the frozen set. The bugs I did find touch at most 40 test items in any one task.

**Checks run:**
- I ran checks on the frozen files in `data/processed/stage3/2025-07-01/tasks/`. They were short srun jobs on the prod partition, reading the files line by line.
- In-scope code is unchanged since the build commit. `build_report.json` records d0bfae4 for all 17 tasks, with `git_dirty: false` and `max_per_split: null`. `git log d0bfae4..HEAD` on the scoped files is empty.

**Clean results:**
- **Split leakage:** every CVE in t01–t06 sits in exactly one split across all six tasks (0 CVEs in more than one split). Every t16/t17 key sits in one split, and no t16 gold CAPEC appears in two splits. No train or dev t16 item lists a test-split pattern in `valid_capecs`.
- **Answer leakage, t01–t03:** gold and `valid_techniques` IDs never appear in the description, in any split.
- **Answer leakage, t16/t17:** no CAPEC or CWE IDs or gold names in the prompts.
- **Answer leakage, t05:** no CVSS vectors in test prompts. For t06, see finding 3.
- **Determinism:** every dict and glob order I followed is sorted or comes from a sorted source. That covers NVD feeds, CTID rows, Mappings Explorer files, CAPEC records and CWE sets.

## Findings

### 1. t04 leaves verbatim CWE names in prompts when punctuation is attached (medium; affects frozen data)
- **Where:** `src/cybercti/data/nvd.py:209`, in `CweNameStripper.find_names`, which does `words = set(text.split())`.
- **Cause:** a name is only searched for when its first word appears as a whitespace token.
- **Failure:** in `...may cause “Exposure of Sensitive Information to an Unauthorized Actor” by local access`, the token is `“Exposure`, so the name is never looked up. The case-sensitive name pattern would have matched. The prompt keeps the gold name (t04_test_CVE-2024-38798, gold CWE-200). Other examples: `CSRF (Cross-Site Request Forgery)` and `A "Reusing a Nonce, Key Pair in Encryption" issue`.
- **Frozen counts:** a full CWE name (two words or more) survives in:
  - 40 of 122,699 test items. In all 40 it is the gold CWE's name, and all 40 are caused by punctuation.
  - 4 of 11,097 dev items.
  - 112 of 213,971 train items (111 caused by punctuation). The usual prefix characters are `(`, `“` and `"`.
- **Second cause, `nvd.py:230`:** `load_cwe_names` collects only `Weakness` and `Category` names. The pinned catalog is CWE 5.0 (2026-10-28), which has 0 `<Category>` elements; they are now `<Grouping>`. Grouping names such as "Permissions, Privileges, and Access Controls" and "Business Logic Errors" are never stripped. This leaves the gold name in 0 test, 2 dev and 19 train items.
- **Fix:**
  - Build `words` from punctuation-stripped tokens, for example `{w.strip('"\'“”‘’([{*`/') for w in text.split()}`.
  - Add `"Grouping"` to the tag tuple at line 230.
- **Test gap:** the leakage check in `tests/test_t01_t06.py:592` only uses unpunctuated names, so it cannot catch this.

### 2. A changed CTID technique set makes old labels count as post-cutoff (low; affects frozen data)
- **Where:** `nvd.py:610`. The Mappings Explorer floor only goes back to an older set if the whole technique set is equal.
- **Failure:** a CVE with {T1574, T1190} in the 15.1 set (KEV 2024-02-09) and {T1190} in 16.1 gets a label date of 2025-07-28. It becomes test with gold T1190, although T1190 had been public for that CVE since 2024.
- **Frozen items (1 per task):**
  - t01_test_CVE-2024-21762 (gold T1190)
  - t02_test_CVE-2024-4879 (gold T1190)
  - t03_test_CVE-2024-20353 (gold T1608.001)
  - The count is the same whether I check the gold only or any accepted technique.
- **Fix:** in `plan_split`, drop a test item when its gold or a valid technique appears for the same CVE and mapping type in any older set. Alternatively, date each technique by its own earliest set.
- **Test gap:** the fixture has no case where the technique set changes.

### 3. Two answer fragments slip through the regex cleaners (low; affects frozen data, 1 test item each)
- **t06, `nvd.py:78`:** `_CVSS_VECTOR_RE` stops at a space inside a vector. t06_test_CVE-2026-7888 keeps `with vector / VC:H/VI:H/VA:H/SC:N/SI:N/SA:N`, half of its gold vector. One t06 train item has the same problem.
  - **Fix:** allow `\s*` around the `/` separators.
- **t04, `nvd.py:110`:** `_CWE_ID_TEXT_RE` needs `\b` after the number, so `Patch_CWE502_20260316.zip` survives. This is t04_test_CVE-2026-51947, whose gold is CWE-502.
  - **Fix:** use `(?!\d)` instead of `\b`.

### 4. t04 gold keeps CWE IDs the catalog has deprecated or that are Groupings (low to medium; label quality)
- **Where:** `src/cybercti/tasks/t04.py:61` takes every `CWE-\d+` that NVD lists. t17 drops unknown, Deprecated and Obsolete IDs; t04 does not.
- **Frozen counts:**

  | Split | Items with such a gold ID | Items where every gold ID is one | Most common IDs |
  |---|---|---|---|
  | Test | 804 | 534 | CWE-613 "DEPRECATED: Insufficient Session Expiration" (377), CWE-377 (63), CWE-264, 320, 189, 840 |
  | Train | 13,821 | 12,748 | CWE-264, CWE-399, CWE-310 (Groupings) |

- **Effect on scoring:** the soft-F1 scorer gives no hierarchy credit for these IDs, because `CweCatalog` only builds adjacency for weaknesses. A model that answers the current replacement CWE gets 0 on those items.
- **Fix:** apply t17's filter to t04 gold, or keep the raw IDs and record the filtered set in extra. Either way, report how many items it removes.

### 5. Mappings Explorer files are ordered by path string, not by date (medium; would bite on a rebuild)
- **Where:** `nvd.py:557` sorts by (ATT&CK version, path string). Directory names are `kev-MM.DD.YYYY`.
- **Failure:** if one ATT&CK version ever holds two KEV sets across a year boundary, `kev-12.01.2025` sorts after `kev-02.13.2026`. The wrong file becomes "newest" and gives the labels, and the backwards loop that sets the label date runs in the wrong order.
- **Frozen data:** not affected; there is one set per version (15.1/kev-02.13.2025 and 16.1/kev-07.28.2025).
- **Fix:** sort by (version, `creation_date` or `mapping_framework_version` parsed as a date, path).

### 6. A shared CAPEC example takes its split from the lowest-numbered owner (low; latent)
- **Where:** `src/cybercti/tasks/_attack_items.py:335` sets the key to `owners[0][0]`; t16.py:57 and t17.py:65 split on that key.
- **Failure:** an example shared by CAPEC-66 (train) and CAPEC-248 (test) goes to train with `valid_capecs=["CAPEC-248"]`. A test pattern's example text then sits in training data.
- **Frozen data:** 0 cases. Only 8 merged records exist, and none pairs a train key with a test owner.
- **Fix:** when the owners' `split_for` results differ, use the most restrictive split (test, then dev, then train), or drop the record.

## Checked and not bugs
- **Gold name in other case:** 20,634 of 122,699 t04 test items contain the gold CWE name in a different case, such as "use after free". The `CweNameStripper` docstring documents case-sensitive matching as the intended design.
- **Old CVEs in the t01–t03 test sets:** 104 of the 119 t01 test CVEs were in KEV before the cutoff. They are test only because their CTID label first appears in the 2025-07-28 set, which follows the documented label-date rule. This makes t01–t03 test mostly old CVEs with new labels, so it measures something different from t04–t06.

My check scripts are in `/tmp/claude-70979/s/790586848608/scratchpad/` (`chk1.py` to `chk6.py`).
