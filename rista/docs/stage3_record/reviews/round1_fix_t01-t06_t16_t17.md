I fixed all five findings. Tests pass: `pytest -q tests/test_t01_t06.py tests/test_t12_t17.py tests/test_data_build.py` gives 49 passed. `ruff format` and `ruff check` are clean on my files. All runs went through `srun --partition=prod`. One decision needs you: the t04 filter drops about 14,000 items (finding 4).

I did not run `git add`, commit or stash, and I did not edit `data/`. My checks only read the frozen pass1 output and `data/raw`. I did not rebuild any data.

**Finding 1: CWE names after punctuation are now found** (`src/cybercti/data/nvd.py`)
- `find_names` (line 216) still uses the raw tokens. It now also adds each token with surrounding quotes (including curly ones), brackets, `*`, backtick and `/` stripped, plus the parts on either side of a `/`. I kept the raw tokens because names whose first word carries a comma ("Permissions, …") only match that way.
- `load_cwe_names` (line 253) now reads `Grouping` as well as `Weakness` and `Category`.
- One addition beyond the finding: `clean()` (line 233) also removes the quote pair that wrapped a removed name. Without it, `“Name” vulnerability` became `“ ” vulnerability`. It only touches quotes directly around a removed name; other empty quotes stay.
- On the frozen data, t04 test descriptions that still contain the gold CWE name go from 40 to 4, and train from 121 to 6. Three of the four test leftovers are not punctuation cases and are not fixed: a plural ("Untrusted Search Paths") and two glued words ("aServer-Side Request Forgery", "Heap-based Buffer Overflowvulnerability"). The fourth is a DEPRECATED name whose CWE (592) the new filter removes from gold anyway.

**Finding 2: Mappings Explorer label dating** (`nvd.py` around line 644; module docstring lines 17-21)
- Rule I used: a label is dated by the oldest set that lists at least one of its techniques for that CVE and mapping type. This replaces "whole set equal, unbroken run back from the newest".
- I chose "any shared technique" rather than "the old set contains the whole new set" because the scorer accepts every listed technique. The second rule would still leave a label that grew from {T1190} to {T1190, T1068} in test, and it can be answered from the old set.
- On the real data exactly three labels move, and all three named items leave test:
  - CVE-2024-21762: the t01 label is now 2024-09-10. The CVE stays test-dated because of its 2025 primary and secondary labels, so the t01 item is dropped.
  - CVE-2024-4879 and CVE-2024-20353: every label is now 2024-09-10, so they go to train or dev.
- For t03 the date still comes from the whole secondary label, before primary duplicates are removed from gold. That can only push an item toward train or drop, which the module docstring already calls harmless.

**Finding 3: CVSS vectors and CWE IDs** (`nvd.py`)
- The vector regex (line 81) now allows whitespace around each `/`, including after the `CVSS:x.y` prefix. This regex runs on every NVD description, so it changes descriptions for all six tasks.
- On a scan of the raw NVD descriptions, CVE-2026-7888 (`… / VC:H/VI:H/…`) is now cleaned. Descriptions with metric text left go from 2 to 1.
- The one left is the `(VVC:N/VI:H/VA:H)` typo in CVE-2024-43658. It is outside the findings and I did not fix it.
- The CWE ID regex (line 115) now ends with `(?!\d)` instead of `\b`, so `Patch_CWE502_20260316.zip` loses `CWE502`. The existing leading check `(?<![A-Za-z])` already handled `_CWE502`. On frozen t04 test this goes from 1 description to 0.

**Finding 4: t04 gold uses t17's CWE rule** (`src/cybercti/tasks/t04.py`, `src/cybercti/catalogs/cwe.py`, `src/cybercti/tasks/t17.py`)
- Rule I used, exactly t17's: if the CWE catalog is loaded, an ID is kept only if it is in `known_cwes` and its status is not Deprecated or Obsolete. `known_cwes` holds only `Weakness` elements, so every Grouping and Category ID is dropped, including live Draft ones.
- I moved this rule into `CweCatalog.is_usable_gold` (`cwe.py` line 44, with `SKIPPED_GOLD_STATUSES` at line 12). t17 now calls it (line 55) instead of its own copy; its output does not change.
- t04 filters gold through it (`usable_cwes`, line 48; used at line 74), drops the item when nothing is left (counted as `no_usable_cwe`), and records the unfiltered IDs in `meta.extra.nvd_cwes_raw` (line 102).
- Decision for you: the effect is large. Counted by re-applying the filter to the frozen pass1 answers:

| Split | Items dropped | Gold reduced |
|---|---|---|
| train | 12,748 | 13,821 |
| dev | 642 | 697 |
| test | 534 | 804 |

  - The IDs dropped most in train are Groupings: CWE-264, 399, 310, 189, 255 and 254.
  - In test the most common is CWE-613, then CWE-377. Both are Deprecated in CWE 5.0.
  - If you want live Groupings kept, both t04 and t17 would need a different rule. That would also change t17's output and what the scorer's CWE graph covers.

**Finding 5: Mappings Explorer file order** (`nvd.py`: `_kev_dir_date` line 571, sort at line 593)
- Files now sort by ATT&CK version, then the date in the `kev-MM.DD.YYYY` folder name, then path.
- No effect on today's data: there is one `kev-` folder per ATT&CK version.

**Versions:** `GENERATOR_VERSION` is now 0.2.0 in t01 to t06. Findings 2, 3 and 5 change shared descriptions and the per-CVE date, and finding 4 changes t04 gold. t16 and t17 are not bumped because their output does not change.

**Tests added** (appended at the end of `tests/test_t01_t06.py`; I did not touch `tests/test_t12_t17.py`):
- `test_cwe_stripper_finds_names_after_punctuation`: curly and straight quotes, parentheses, `**`, backtick, `[]`, `/`, the comma first-word case, and empty quotes elsewhere left alone.
- `test_load_cwe_names_reads_groupings`: a CWE 5.0-style XML with Groupings.
- `test_ctid_label_dated_by_oldest_set_sharing_a_technique`: a set that shrinks, one that grows, and one with no overlap that stays test.
- `test_mapping_explorer_sets_sorted_by_dir_date`: `kev-12.01.2024` against `kev-02.13.2025`.
- `test_strip_cvss_spaced_vector` (3 cases).
- `test_cwe_id_inside_file_name_is_removed`.
- `test_t04_gold_uses_t17_cwe_rule`: a Grouping, an Obsolete Grouping, Deprecated, Obsolete and unknown IDs, an item dropped when nothing is left, `nvd_cwes_raw`, and agreement with t17's rule.

**Other notes:**
- Other agents changed the `capec_records(capec, ctx.split_for)` lines in `t16.py` and `t17.py` while I worked. Those lines are not mine; I left them alone.
- I added no `docs/worklog.md` entry because docs are outside my file list.
- I ran an empty `python3` heredoc on the login node by mistake. It executed nothing.
- My temporary check scripts under `.cache/agent_scratch` are deleted.
