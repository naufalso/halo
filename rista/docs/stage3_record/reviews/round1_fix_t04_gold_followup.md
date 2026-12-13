t04 now keeps live Groupings and Categories as gold, and t17 is back to its own Weakness-only rule. Test runs pass: `tests/test_t01_t06.py`, `test_t12_t17.py`, `test_data_build.py` and `test_catalogs.py` give 54 passed. I added `test_catalogs.py` because `cwe.py` changed. `ruff format` (it reformatted `cwe.py`) and `ruff check` are clean on my files. Everything ran through `srun --partition=prod`, with no git writes and no changes to `data/`.

**New t04 rule.** An NVD CWE ID stays in gold if the pinned catalog lists it as a Weakness, Category or Grouping and its status is not Deprecated or Obsolete. An item is dropped only when no ID is left, and `meta.extra.nvd_cwes_raw` still records the unfiltered IDs.
- `src/cybercti/catalogs/cwe.py`: the catalog did not store status for Groupings or Categories, so `from_xml` now also fills a new `entry_statuses` dict (CWE ID to Status) for all three entry kinds, around line 75. On the pinned CWE 5.0 file it holds 1,415 entries.
  - `known_cwes`, `statuses` and `names` are unchanged and still Weakness-only (984 entries), so the scorer's CWE graph and t17 see the same data as before.
  - `is_usable_label` (line 48) applies the rule. It replaces my earlier `is_usable_gold`, which nothing else used.
- `src/cybercti/tasks/t04.py`: `usable_cwes` (line 49) now calls `is_usable_label`, and the module docstring states the new rule. `GENERATOR_VERSION` stays 0.2.0.
- `src/cybercti/tasks/t17.py`: my edits are reverted. Its own `SKIPPED_CWE_STATUSES` set and `known_cwes` check are back, and its only remaining diff is the other agent's `capec_records(capec, ctx.split_for)` line.

**Test:** `test_t04_gold_uses_t17_cwe_rule` is renamed to `test_t04_gold_keeps_live_cwe_entries_only` (`tests/test_t01_t06.py` line 915), and the CWE 5.0 test XML gained a live Category (CWE-399). It checks:
- A live Weakness (CWE-200) and a live Grouping (CWE-310) are kept.
- A Deprecated weakness, an Obsolete weakness and an unknown ID are dropped.
- A CVE with only an Obsolete Grouping (CWE-264) gives no item.
- A CVE with only a live Category (CWE-399) keeps it.
- `nvd_cwes_raw` holds the unfiltered list.
- `known_cwes` and `statuses` are still Weakness-only, and t17 still excludes CWE-310 and CWE-399.

**New counts**, from re-applying the rule to the frozen pass1 t04 answers (not a rebuild):

| Split | Items | Items dropped | Gold reduced | Before this change (dropped / reduced) |
|---|---|---|---|---|
| train | 213,971 | 5,718 | 6,220 | 12,748 / 13,821 |
| dev | 11,097 | 288 | 314 | 642 / 697 |
| test | 122,699 | 445 | 580 | 534 / 804 |

Top dropped IDs (number of items where that ID was removed from gold):

| Split | Top dropped IDs |
|---|---|
| train | CWE-264 Obsolete 5,183; CWE-613 Deprecated 359; CWE-16 Obsolete 297; CWE-17 Deprecated 157; CWE-377 Deprecated 66; CWE-320 Obsolete 47; CWE-92 Deprecated 30; CWE-592 Deprecated 22 |
| dev | CWE-264 251; CWE-613 26; CWE-16 15; CWE-17 8; CWE-92 4; CWE-377 3; CWE-320 2; CWE-249 Deprecated 2 |
| test | CWE-613 377; CWE-377 63; CWE-264 62; CWE-320 59; CWE-16 5; CWE-391 Deprecated 5; CWE-701 not in catalog 3; CWE-592 2 |

Most of the remaining train drop is CWE-264 (Permissions, Privileges, and Access Controls), which CWE 5.0 marks Obsolete. Live Groupings such as CWE-399, 310, 189 and 255 are now kept.

Findings 1, 2, 3 and 5 are unchanged from my first report.
