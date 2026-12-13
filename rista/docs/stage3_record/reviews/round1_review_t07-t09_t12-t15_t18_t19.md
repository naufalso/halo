Scoped review of PR #4: t07-t09, t12-t15, t18, t19, detections.py, attack_data.py and their tests. I found six issues. Two affect the frozen set: a technique-ID leak in t09 and dev records leaking into train through t18. No test item leaks into train or dev in any scoped task. I checked every finding against the frozen files in `data/processed/stage3/2025-07-01/tasks/` with srun jobs.

**1. HIGH: t07-t09 miss technique IDs that are glued to letters.** `src/cybercti/data/detections.py:37-39`
- `_TECH_ID_RE` only masks an ID with no letter or digit on either side. So `AtomicTestT1105.js`, `AtomicRedTeamT1546.011`, `T1036_003` inside identifiers, and `...\Services\T1205PacketCapture` stay in the prompt.
- Frozen count: 1 test item, `t09_test_0284704c-…`, shows `T1205` (the parent of its gold `T1205.002`). 9 clean train items show their exact gold ID: T1105, T1546.011, T1036.003, T1091, T1027, T1048.002, T1018. t07 and t08 have none.
- The test `_LEAK_ID_RE` (`tests/test_t07_t09.py:24`) uses the same boundaries, so it cannot see these.
- Smallest fix: also mask letter-adjacent `(?<!\d)T\d{4}(?:[._]\d{3})?(?!\d)` tokens, but only when the token is a real ATT&CK technique ID (active or revoked). Dropping the boundaries without that check would also rewrite `Time_Event4722` and `Event4723` in t07 KQL and `4sgryt3436` in t08. With the catalog check, it changes only the t09 tokens listed above. Rebuild t09, or drop the 10 items.

**2. Frozen dev records leak into train through t18 (dev only, zero test items).** By your rubric, leakage in the frozen set rates high; I would treat it as medium because no test item is involved. `src/cybercti/tasks/t18.py:57-63, 199-215`
- t18 splits by relationship `created` date and assigns dev or train by group ID. It ignores the per-record split that t12-t15 use, so one sentence can sit in different splits across tasks.
- Frozen count: 68 of 142 t18 train items label, as technique claims, sentences from 92 records that are t12-t14 dev items (all 92 are still in `dev.clean`). Training on t18 therefore inflates t12-t14 dev scores.
- All 10 t18 dev items contain labelled targets from 96 t12 train records, so t18 dev is not independent of training.
- `check_invariants` in `tests/test_t12_t17.py` leaves t18 out, so nothing tests this.
- Smallest fix: in `generate()` only, for train and dev, map each relationship to its procedure record and keep only relationships where `ctx.split_for(rec.key, rec.date)` equals the dossier's split, like t15 does. The default path that reproduces Stage 1 `t18_test` stays untouched.

**3. LOW: the t12 `gold_name_in_text` flag counts the generic words "Tool" and "At".** `src/cybercti/tasks/_attack_items.py:246`
- `mask_term_map` keeps 2-letter terms, so "Tool" (T1588.002) and "At" (T1053.002) count as gold names. t07-t09 skip both (`detections.py:53`).
- Frozen count: 14 t12 test items are flagged only by the word "tool". Example: "deployed multiple publicly available tools including PuTTY…", gold T1588.002. Train has 79 such items for Tool and 6 for At; dev has 4.
- The match is literal, so this is an inconsistency with the t07-t09 rule rather than a plainly wrong label. It moves 14 test items out of the name-free eval slice.
- Fix: apply the same `{"at", "tool"}` skip in `names_in_text` or `technique_names`.

**4. LOW: the t15 masker misses a group name joined by an underscore.** `_attack_items.py:253`
- The `(?<![\w])` boundary treats `_` as part of a word, so `!READ_ME_MEDUSA!!!.txt` keeps "Medusa".
- Frozen count: 1 test item, `t15_test_G1051_b1`, keeps "Medusa", a `gold_aliases` entry for its own group (G1051). Separately from that, "Cobalt" inside "Cobalt Strike" in 3 train items is protected on purpose.
- Fix: use `(?<![A-Za-z0-9])` and `(?![A-Za-z0-9])` as the boundaries in `mask_term_map`.

**5. LOW: t09 computes `gold_name_in_text` on the raw fields, not on the prompt.** `src/cybercti/tasks/t09.py:447-450`
- The flag misses the `Executor: powershell` line, which names the gold technique PowerShell for T1059.001.
- Frozen count: 8 train items are wrongly False; no test items. t07 and t08 match a recompute on the prompt exactly (0 mismatches).
- Fix: compute the flag on the final user content.

**6. LOW: `_MITRE_TAG_RE` corrupts query text.** `detections.py:41`
- It rewrites any `attack.xxx` token, so the SPL field `All_Risk.annotations.mitre_attack.mitre_tactic_id` becomes `mitre_[MITRE_TAG]`. This is not a leak, but the query no longer reads correctly.
- Frozen count: 2 t08 test items and 1 t07 train item.
- Fix: match only `attack.t\d{4}…`, `attack.ta\d{4}` or tactic shortnames, and do not match after `_`.

**Checked and clean:**
- **t08/t19 key:** splits and dates agree for all 434 t19 items; 9 have no t08 item. One latent risk: t19 does not lowercase the detection ID (`t19.py:639`) while t08 does (`detections.py:977`). No Splunk ID is uppercase today, so nothing is affected.
- **Blocklist:** no blocklisted relationship appears in t15 or t18 clean train/dev, and test is unfiltered. Its only test is in `tests/test_data_build.py`, which is outside scope.
- **t18 test sentences:** none of the 600 appear in any clean train/dev file of t12-t15 or t18. 3 merged records straddle the cutoff (APT38, Star Blizzard, Grandoreiro); I did not check why they don't show up.
- **ID removal in t12-t14:** no revoked or real technique, tactic or mitigation ID remains in the prompts. The only ID-like tokens left are the names T9000 and TA2541.
- **Licences:** all t12-t15 and t18 rows say "MITRE ATT&CK Terms of Use".
- **t19 normal events:** 193 of 364 train items use, as normal events, events that are attack events of t19 test items. They come from logs dated before the cutoff, which is the documented design, and no attack event is shared between train and test.

**Housekeeping:**
- My read-only check scripts are in the gitignored `$PROJECT_DIR/workspace/CyberCTI-stage3/.cache/review/` (check.py to check6.py). I left them for you to delete.
- `git status` shows an uncommitted change to `scripts/fetch_cisa_advisories.py` (+61/-2, modified at 13:16 today). I did not make it; it probably comes from another session, and I left it alone.
