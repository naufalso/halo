# 03 Rewards

Draft weights; set Thu Dec 3, frozen Tue Dec 8.

Every reply must parse as JSON, else score 0 and count a parse failure. Strip the reasoning channel (gpt-oss `analysis` channel, Gemma thinking block) before parsing. Scores are in [0, 1]. Every scorer also returns Minerva's original score where one exists, and every table reports both.

## Scorers

- **Technique rule (t01 to t03, t07 to t10, t12):** exact sub-technique 1.0; same parent 0.5 (parent-only answer or sibling sub-technique); same tactic 0.2 (may drop to 0.1 after measuring what random guesses earn); else 0. Score against every valid answer for the item and take the best. Minerva: 1 / 0.5 / 0.
- **Set F1 (t11, t13):** 2|P∩T| / (|P|+|T|); 1.0 if both are empty. Same as Minerva.
- **CWE soft F1 (t04, t17):** credit by distance in the CWE research view (CWE-1000): exact 1.0, parent or child 0.5, two steps 0.25, further 0. Precision takes each predicted ID's best credit, recall each true ID's best credit, then F1. Drop items labelled NVD-CWE-Other or NVD-CWE-noinfo. Example: true CWE-79, answer CWE-80 (child) earns 0.5. Minerva: set F1 on exact IDs.
- **Mitigation soft F1 (t14):** full credit for mitigations linked to the exact technique; half credit in precision for mitigations linked only to its parent. Parent-only mitigations do not count toward recall, so they never cover a missed exact mitigation.
- **CVSS rule (t05, t06):** invalid vector 0; otherwise 0.8 × metric credit + 0.2 × (1 − |score gap| / 10). Confidentiality, integrity and availability carry half the metric credit. A one-step miss on an ordered metric earns half that metric's credit. Accept either the NVD or the CNA vector when they differ. Example: true AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N (data leak, 7.5) vs answer with C:N/I:N/A:H (outage, 7.5): Minerva 1.0, ours 0.73. Minerva: max(0, 1 − |score gap| / 10) for a valid vector.
- **Attribution rule (t15):** alias-aware ranked list of at most 3; positions 1, 2, 3 score 1.0, 0.3, 0.1; more than 3 names scores 0. Minerva splits on commas and scores 1 if any name is an alias, so a list of popular groups scores 1. We close that loophole.
- **CAPEC rule (t16):** exact 1.0; parent or child pattern 0.5; else 0. Minerva: exact match.
- **Cited profile rule (t18):** per claimed technique, technique-rule credit only if a cited sentence supports it (the sentence carries that technique in ATT&CK's group-to-technique relationships); uncited claims score 0; combined with recall over gold techniques. Time split by the relationship's created date.
- **Sigma execution rule (t19):** validity gate (YAML, schema, pySigma compiles); then 0.6 × share of attack events matched × (1 − false alarm rate on normal logs) + 0.2 × (1 − false alarm rate) + 0.1 × right log source + 0.1 × right technique tag. Every item needs both attack and normal logs. A rule that fires on every event scores at most 0.2. A rule that fires on no attack event scores 0. A rule that uses YAML aliases, or a rule whose matching takes more than 2 seconds of CPU time (or one `|re` match longer than 2 seconds), fails the validity gate.

## Checks before trusting a scorer

The exact answer always scores highest; a hedge never beats a committed guess.

Hedges to test: a list of guesses, a parent-only answer, one fixed typical answer (such as the most common CVSS vector), citing every sentence, wildcard or empty-match Sigma rules.

Measure the share of mixed groups (8 samples per prompt with different scores) under Minerva's rule and ours.

For the writeup, run an ablation with Minerva's rewards vs ours on the same data.
