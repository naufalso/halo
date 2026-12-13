# Benchmark scale-up audit, Track B: t15 attribution and t18 cited actor profile (Phase 1)

Dec 10, 2026. Audit only: no API calls, no labels. Outputs, scripts and logs are under
`$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_B/` (called `track_B/` below).
Cutoff 2025-07-01. Frozen sizes: t15 test 258 (178 group descriptions, 80 procedure bundles), t18 test 20.

## Summary

- The frozen tests already use the main post-cutoff ATT&CK material. Rebuilding t15 and t18 from ATT&CK 20.1 with the repo generators gives the frozen test items exactly (258 of 258 and 20 of 20 identical prompts and answers). There are 722 post-cutoff group procedure sentences (80 bundles) and 726 post-cutoff group-to-technique relationships (20 dossiers). Refreshing ATT&CK adds nothing.
- Growth from ATT&CK with the existing item format and scorer is small. t15 gains 6 campaign-sentence bundles, 2 campaign descriptions and 1 bundle at a lower minimum. t18 gains 32 extra dossiers built from relationships the frozen dossiers did not sample, plus 4 at a threshold of 2.
- Growth from ATT&CK with new item kinds is larger. t15 gains 107 bundles of post-cutoff software procedure sentences for software that ATT&CK links to exactly one group; these need software names masked as well. If software names are treated as content (as campaign names are below), 61 bundles remain, rebuilt from the 33 software that ATT&CK created after the cutoff and whose names are not in training. t18 gains 8 campaign dossiers (22 if a campaign may have several), which need "Target campaign" in the prompt.
- Advisories add almost nothing that can be redistributed. 19 CISA AA advisories fall on or after the cutoff (15 by publication, 4 by revision); 6 are `us_gov`. None of the 6 is about an Enterprise ATT&CK group, and only AA26-097A names an actor at all (industry names, an ICS actor). FBI IC3 lists 50 post-cutoff CSAs; authorship cannot be judged from the listing. NSA's listing returned HTTP 403.
- Under the strict subject rule (drop an item whose actor name or alias appears in any training set), no item whose answer is an ATT&CK group survives as counted. That includes all 258 frozen t15 and all 20 frozen t18 test items. With false-positive ID hits removed, only 3 groups first named after the cutoff survive (TeamPCP, Water Galura, The Gentlemen), and a model cannot know those names. Under a content-level rule (the item's own post-cutoff sentences, new campaign names and advisory IDs), almost all ATT&CK items survive. See "Subject check" for the counts and the open decision.
- Recommendation: go for ATT&CK-derived growth only, as a new benchmark version with two new item kinds, under the content-level rule. Realistic ceiling: t15 258 + 62 = 320 items (142 time-held-out bundles), or 366 if software names are not treated as content; t18 20 + 35 + 5 to 16 = 60 to 71 dossiers on 29 targets. No-go for advisory-derived items: licence, actor coverage and duplication with ATT&CK all block them.

## Sources

"Cand." counts items dated 2025-07-01 or later that are not already in the frozen test. "Survive" gives strict reading / content reading. Labels: `source_original` items need a masking and leakage check only; `ai_draft_human_verified` items need the full protocol. Minutes and tokens are per item. Tokens are characters divided by 4 (method below).

| Source | File or URL | Licence; item text redistributable | Cand. | Survive (strict / content) | Fit with format and scorer | Label min | Tokens, two judges (in / out) | Risks |
|---|---|---|---:|---|---|---:|---|---|
| ATT&CK 20.1 group procedure sentences (t15 bundles, frozen) | `data/raw/catalogs/attack/enterprise-attack.json` | ATT&CK Terms of Use; yes, as for the frozen test | 0 new (80 frozen) | frozen 80: 0 / 78 | in use | n/a | n/a | unique malware names (11 frozen bundles name one) |
| ATT&CK 20.1 group descriptions (t15, frozen) | same | yes | 0 new (178 frozen) | frozen 178: 0 / 178 | in use; not time-held-out | n/a | n/a | every group's `modified` date is on or after the cutoff in 20.1 (bulk update), so 178 descriptions carry post-cutoff dates while their text is mostly older |
| ATT&CK 20.1 campaign procedure sentences (t15) | same | yes | 6 bundles (48 sentences, C0057 and C0060), 6 at minimum 3 | 0 / 0 | existing format and scorer (campaign names already masked as `[CAMPAIGN]`) | 2 | 1,800 / 2,600 | both campaigns describe pre-cutoff events (STIX `first_seen` to `last_seen`: C0057 2022-11 to 2023-03, C0060 2024-06 to 2024-09) whose names are in mid-training and web seeds |
| ATT&CK 20.1 campaign descriptions (t15) | same | yes | 2 (C0057, C0060) | 0 / 0 | existing format (`description` kind) | 2 | 1,400 / 2,600 | same as above |
| ATT&CK 20.1 groups below the bundle minimum (t15) | same | yes | 1 (a group with 3 sentences at `MIN_BUNDLE=3`) | 0 / 1 (counted, not a row in candidates.jsonl) | existing format, generator constant change | 2 | 1,800 / 2,600 | 3-sentence bundles are weak evidence |
| ATT&CK 20.1 software procedure sentences (t15, new kind) | same | yes | 107 bundles (998 sentences of 89 single-group software; the bundles use 69 of them, 17 groups) | 0 / 107 on sentences; 41 of 107 hold only software created after the cutoff with names absent from training (86 hold at least one); rebuilt from that software alone, 61 bundles in 11 groups | new item kind: mask software names too; same answer format and scorer | 3 | 1,800 / 2,600 | malware names are the strongest leak; 24 of the 57 bundle software created after the cutoff already have names in training; 17 groups only, 17 bundles from Mustang Panda, 14 from TeamPCP; attribution rests on ATT&CK's group-software link |
| ATT&CK 20.1 group-to-technique relationships (t18) | same | yes | 32 extra dossiers (14 groups with more than 15 relationships) + 4 at threshold 2 (+10 at threshold 1) | 0 / 35 | existing format and scorer | 3 | 3,700 / 2,600 | extra dossiers repeat a target group; cluster bootstrap needed |
| ATT&CK 20.1 campaign-to-technique relationships (t18, prompt change) | same | yes | 8 campaigns at threshold 3 (2 attributed, 6 unattributed); 22 dossiers with up to 15 targets each | 5 / 5 (the campaign is the subject; counted from `term_hits` on the campaign names, as `candidate_subject_check.jsonl` does not test names for these rows) | scorer fits (uses `sentence_techniques`); prompt says "Target campaign" | 3 | 3,700 / 2,600 | 3 of 8 campaign names are in training (3CX, AkaiRyū, Digital Eye; events 2022 to 2024 by `first_seen`). Of the 5 that pass, C0058, C0062 and C0064 are wholly after the cutoff; C0059 (2024-10 to 2025-09) and C0063 (2025-03 to 2025-12) straddle it |
| CISA AA advisories | `data/raw/sources/cisa_advisories` | per advisory: `us_gov` yes; `joint_review_needed` and `third_party` no | 19 (15 published, 4 revised); 6 `us_gov` | t15 9 / 10 of 19; t18 8 / 10 of 18. Strict survivors are advisories with no extracted actor name. Content: 17 of 19 and 16 of 18 if page-chrome links and 1 or 2 shared sentences are ignored (AA23-320A and AA24-109A still fail: their original versions are in training) | t15 needs a new variant for actors outside ATT&CK; t18 fits only advisories that name an actor | t15 15, t18 30 | t15 34,600 / 4,800; t18 30,600 / 7,600 | 0 `us_gov` advisories about an ATT&CK group; ATT&CK already cites AA25-239A (52 times) and AA25-071A (51 times), so those actors' facts are in the ATT&CK test |
| FBI IC3 CSAs | https://www.ic3.gov/CSA/2025, /CSA/2026 (listing fetched Dec 10) | undetermined from the listing; many are joint (one has a Japanese-language edition); PDFs not fetched | 50 listed; 11 match a CISA AA page by date, 4 match AA25-239A and three advisories revised after the cutoff; 3 of the rest name an ATT&CK group in the title | 0 / 3 | as CISA | as CISA | as CISA (PDF length not measured) | authorship unknown without the PDFs; the 3 actors (Contagious Interview, TeamPCP, Kimsuky) are already t15 and t18 test subjects |
| NSA cybersecurity advisories | https://www.nsa.gov/Press-Room/Cybersecurity-Advisories-Guidance/ | not assessed | listing returned HTTP 403 to curl | n/a | n/a | n/a | n/a | post-cutoff NSA products seen here are co-sealed CISA AA advisories (11 of the 19 list NSA) |

## Counting method and scripts

All Python ran on `prod` through srun with `$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python` and `PYTHONPATH=$PROJECT_DIR/workspace/CyberCTI/src`. That checkout is at the same commit as this branch, and the generator and catalog files are identical.

| Step | Script (`track_B/scripts/`) | Output (`track_B/`) |
|---|---|---|
| Sanity gate, ATT&CK 17.1 / 18.0 / 20.1 counts, t15 and t18 growth, CISA, IC3 | `count_track_b.py` via `run_count.sh` | `run1/counts.json`, `run1/candidates.jsonl`, `run1/cisa_post_cutoff.jsonl`, `run1/ic3_csa_post_cutoff.jsonl`, `run1/attack_group_campaign_changes.jsonl` |
| Software procedure sentences | `count_software.py` | `run1_software/software_counts.json` |
| Software bundle candidates | `add_software_candidates.py` | `run2/candidates.jsonl` |
| CISA advisories missed by the release-date filter, IC3 duplicates dropped | `add_cisa_extra.py` | `run3/candidates.jsonl`, copied to `candidates.jsonl` (final, 477 rows; see `README.txt`) |
| Subject and content keys in training sets | `scan_training_v2.py` via `run_scan_v2.sh` (8 CPUs) | `run3/scan/scan_report.json`, `run3/scan/candidate_subject_check.jsonl` |
| Software novelty (created date, names in training; jq over STIX and `scan_report.json`) | jq (inputs and outputs in the folder) | `run3/software_novelty/` |
| Software bundles rebuilt from new, unseen software; recall check of the sentence matcher | `rebundle_and_recall.py` | `run3/checks/rebundle_and_recall.json` |
| Strict reading per group without bare IDs (jq over `scan_report.json`) | jq | `run3/checks/strict_by_group_no_ids.jsonl` |
| IC3 and NSA listings | curl, plain client string | `fetched_listings/` with `FETCH.txt` |

Details:
- Sanity gate: `t15.generate` and `t18.generate` on a `GenContext` (cutoff 2025-07-01, seed 42, raw dir `$PROJECT_DIR/.../data/raw`) reproduce the frozen test files item for item, so every increment below excludes frozen material.
- ATT&CK: raw STIX of 17.1, 18.0 and 20.1 keyed by STIX ID before the active filter, for creation dates, renames, alias changes and `revoked-by`. t15 and t18 counts use the repo's own `procedure_records`, `ctx.split_for`, `_bundle_sizes`, `build_group_mask` and `mask_group_text`.
- t18 extra dossiers: relationships of a group that its frozen dossier did not sample, matched by normalised sentence, cut into chunks of 15 with at least 3 targets.
- CISA: `release_date` on or after the cutoff, plus `release_date` missing or earlier with `last_revised_date` on or after it. Actor mentions were counted with whole-word, case-sensitive matches of ATT&CK 20.1 group aliases of 4 characters or more, in the body between the H1 and the footer. "Names an ATT&CK group" means a match in the title or 3 or more body mentions of one group. The index field `named_groups` is a dictionary match over the whole page and is noisy (AA18-284A lists Qilin), so it is reported but not used for counts.
- IC3: titles and dates from the 2025 and 2026 CSA listing pages, deduplicated against CISA by date and title word overlap, then by exact title for revised advisories.
- Subject check (my own scan; the shared inventory was not READY): every JSON row of 8 training-set groups, about 3.6 million rows. Sets: Stage 3 frozen train and dev, mid-training v1 (`v1-chat` and `final`), mid-training v2 (`v2d_g30`, `v2d`), SFT v2 (`r9_data` and the label-arm file), scale-up SFT Stage 1 (`v3a`, `final`), Stage 2 (`final/*/sft_train.jsonl`, `general_rows.jsonl`), RLVR v2 items, and the web seeds (`raw_local_never_publish`, read in place, keys and counts only).
  - Strict reading: any non-ambiguous name or alias, or the ATT&CK group ID, of the subject in any row. Single words in the system word list and names under 4 characters (for example Play, Inception, APT1) are not counted.
  - Content reading: the item's own post-cutoff sentences (exact normalised sentences of 8 or more words, minus sentences that also occur in pre-cutoff ATT&CK relationships or pre-cutoff CISA advisories), names of campaigns created on or after the cutoff, and advisory IDs.
  - Campaign IDs are not used: C0057 to C0064 hit only rows of model reasoning that list IDs one after another ("C0057 = ?").
  - Recall of the sentence matcher: with pre-cutoff relationship sentences as keys, it finds 13,523 of 13,826 pre-cutoff relationships (97.8%) in the t12 to t14 train and dev files. So the zero hits for post-cutoff sentences are not a matcher failure. Paraphrases are not measured.
  - The shared join will not reproduce the content column. Its "content keys only" reading includes `attack_id`, which holds the answer group's ID, and group IDs are in training for every group. It will therefore show about zero content survivors for Track B. Bare IDs of objects created after the cutoff also produce false positives there.

## ATT&CK versions

Counts on active objects of each local STIX file; "post" means created on or after 2025-07-01.

| Version | Groups (post) | Campaigns (post) | Campaigns attributed to a group | Group-to-technique relationships, post | Campaign-to-technique relationships, post |
|---|---:|---:|---:|---:|---:|
| 17.1 | 166 (0) | 47 (0) | 23 attributed-to relationships | 0 | 0 |
| 18.0 | 172 (5) | 52 (3) | 27 relationships, 3 post | 268 | 76 |
| 20.1 | 178 (11) | 57 (8) | 25 of 57 campaigns (26 relationships); 2 of the 8 new ones (C0057 to G1049, C0060 to G1054) | 726 | 270 |

The 11 new groups are G1049 to G1059. 5 came with 18.0 and 6 with 19.x or 20.x; AppleJeus (G1049) was created in 18.0 with C0057. The 8 new campaigns are C0057 to C0064. All `source_original` labels come from these relationships.

## t15: what fits the existing format

- Item format: a masked group description, or a bundle of 5 to 10 masked procedure sentences. The answer is a ranked list of at most 3 groups, scored 1.0, 0.3 and 0.1 by `_score_attribution`.
- Post-cutoff ATT&CK material: 722 group sentences (all in frozen bundles; 10 groups have only 1 to 3 sentences) and 270 campaign sentences. Of the campaign sentences, 222 belong to 7 campaigns with no attributed group, so they have no answer; 48 belong to 2 attributed campaigns and make 6 bundles. There are also 1,447 software sentences, which t15 does not use.
- Does the answer group have to exist in ATT&CK? Not for the scorer's mechanics. `_group_matches` accepts a prediction whose normalised key equals the gold name or any `meta.extra.gold_aliases` entry, and the ATT&CK catalog only adds alias matches. So an actor outside ATT&CK scores if the item carries a curated alias list. Three things block it in practice:
  - The system prompt asks for "the MITRE ATT&CK threat group".
  - Aliases missing from the item's list fail.
  - A model cannot name an actor first named after its training cutoff, so such an item measures only guessing.
- So advisory items about non-ATT&CK actors (Interlock, Gunra, SafePay, CyberAv3ngers, UNC6040) would be a new task variant. The 11 groups created after the cutoff are in ATT&CK 20.1, which the scorer loads, so they need no alias update.

## t18: counts at the generator's threshold and below

`generate_t18_items` keeps a group with at least `min_target_sentences=3` post-cutoff relationships, samples at most 15 targets, and fills to 30 sentences with distractors from other groups' post-cutoff relationships. The 726 group relationships and 270 campaign relationships give:

| Threshold | Groups | New over frozen | Campaigns (attributed / unattributed) |
|---:|---:|---:|---|
| 5 | 19 | 0 | 8 (2 / 6) |
| 3 (generator) | 20 | 0 | 8 (2 / 6) |
| 2 | 24 | 4 | 8 |
| 1 | 30 | 10 | 9 |

14 groups have more than 15 post-cutoff relationships. The relationships their frozen dossiers did not sample make 32 more dossiers with the existing prompt and scorer. Campaigns hold 18 to 66 relationships each (C0014 has 1), so one dossier per campaign gives 8, or 22 with several per campaign. Group and campaign relationships pooled per group reach 3 for 21 groups (one more than groups alone).

## Subject check: two readings (open decision)

Counts from my scan of `run3/candidates.jsonl` (`run3/scan/`). The shared inventory was not READY when I finished, so the orchestrator's join is still pending.

| Candidates | Items | Strict survivors | Content survivors |
|---|---:|---:|---:|
| t15 frozen test (reference) | 258 | 0 | 256 |
| t15 new campaign bundles and campaign descriptions | 8 | 0 | 0 |
| t15 new software bundles | 107 | 0 | 107 on sentences; 41 with software names as content (61 if rebuilt) |
| t18 frozen test (reference) | 20 | 0 | 18 |
| t18 new group dossiers | 36 | 0 | 35 |
| t18 campaign dossiers | 8 | 5 | 5 |
| CISA advisories, t15 / t18 | 19 / 18 | 9 / 8 | 10 / 10 |
| IC3 CSAs not in CISA (t15) | 3 | 0 | 3 |

How the readings were counted:
- Strict: a name, alias or group ID of the subject in any of the 8 training sets. The names are common in training; rows per set range up to 7,397 for Lazarus and 5,350 for APT28. They are frequent even for groups ATT&CK added after the cutoff: Contagious Interview, MirrorFace and ShinyHunters appear in mid-training v2 and the web seeds, and Storm-0501 in SFT Stage 2.
- Strict, groups with no real hit: some IDs of groups created after the cutoff hit only false positives. G1056 matches a hotel guest ID in a general SFT row, and G1050 and G1056 appear in model reasoning that guesses IDs. Recomputed per group from the saved hits with bare IDs left out (`run3/checks/strict_by_group_no_ids.jsonl`), 12 of 178 groups have no name hit:
  - 9 only because every name is a dictionary word or very short (Equation, RTM, NEODYMIUM, PLATINUM, Rancor, Whitefly, Chimera, Windigo, Play). These are old groups and count as failing.
  - Medusa Group (G1051): its stem "Medusa" is a dictionary word and also a ransomware name from before the cutoff (AA25-071A). It counts as failing.
  - Water Galura (G1050) and TeamPCP (G1056) have no hit.
  - The Gentlemen (G1058) has a single hit, an unrelated book title.
  
  So 3 groups survive: TeamPCP, Water Galura and The Gentlemen. That gives 9 frozen t15 items, 3 frozen t18 dossiers, 19 new software bundles and 2 new t18 dossiers. A model cannot name a group it never saw, so these are the items it cannot answer except by guessing.
- Strict, CISA rows: the advisory rows that survive are those with no extracted ATT&CK actor name (Interlock, Gunra and SafePay are not ATT&CK groups). Their real status needs the actor names that an AI draft would extract.
- Content, frozen items: 4 frozen items fail only because the post-cutoff relationship cites a pre-cutoff advisory that is in training. These are t15 Scattered Spider bundles b1 and b2 and t18 Scattered Spider (AA23-320A), and t18 APT38 (AA20-239A). The sentence is new. AA23-320A was revised on 2025-07-29, so the cited facts may come from the revision, and only its earlier version is known to be in training.
- Content, CISA rows:
  - 4 post-cutoff advisory IDs (AA26-237A, AA26-251A, AA26-281A, AA26-293A) appear only as "related advisories" links in pre-cutoff `us_gov` pages. Those pages were scraped in Dec 2026, so the links carry post-cutoff titles into 10 rows each of `seeds_all_v2c.jsonl` and `seeds_all_v2d.jsonl` and 2 rows of the final `v2d` corpus. For example, the SafePay title is in 15 seed rows.
  - Apart from those links, no post-cutoff advisory has more than 2 of its 93 to 1,036 new sentences in training.
  - The original versions of the revised AA23-320A and AA24-109A are in training.

The strict rule fails every item whose answer is an ATT&CK group, the frozen tests included. Group names are everywhere in training: in every one of the 8 scanned sets, including the Stage 3 train split itself, where t12 to t15 train items describe the same groups before the cutoff. This is inherent to attribution: the task asks for a known actor, so the actor's name must be known. Applying the strict rule to t15 and t18 removes both tasks. The content-level reading asks the question the rule is meant to answer, namely whether the model saw this item's post-cutoff evidence.

- No post-cutoff ATT&CK procedure sentence was found in any training set. Of 2,445 post-cutoff relationships (group, campaign and software), 2 share a sentence with a training row, and both sentences also occur in pre-cutoff ATT&CK text.
- Group descriptions are not time-held-out (Stage 3 already says so), but none of the 463 description sentences of 8 or more words that are not also relationship text appears verbatim in our training sets.
- New-campaign items fail the content reading because their campaign names are in training. "ATT&CK object created after the cutoff" does not mean "event after the cutoff".
- Software bundles: applying the same logic to software names, 41 of 107 bundles hold only software created after the cutoff with names absent from training. Rebuilt from that software alone, there are 61 bundles. The other software names (24 of 57 post-cutoff software, and 11 of the 12 older ones; the 12th only as a dictionary word) are in training.

Decision for the user: strict rule (Track B yields nothing, and the frozen t15 and t18 tests would also fail it) or content-level rule for t15 and t18 (the counts in the recommendation), and within the content rule, whether software names count as content (61 or 107 software bundles). When the orchestrator runs the join over `candidates.jsonl`, its strict column should match mine up to ID false positives; its content column needs the note above.

## Label effort and judge tokens

Assumed routing: 80% `ai_agree` and 20% `ai_disagree` for ATT&CK items; 60% and 40% for advisory items.

| Item kind | Label source | Person's task | Quick accept / full review (min) | Mean min |
|---|---|---|---|---:|
| t15 group or campaign bundle, description | `source_original` | check masking and leakage (residual names, unique malware, infrastructure, victims) | 1.5 / 4 | 2 |
| t15 software bundle | `source_original` | as above plus software names and their aliases | 2 / 6 | 3 |
| t18 dossier (ATT&CK) | `source_original` | check that targets describe the target and distractors do not | 2 / 6 | 3 |
| t15 advisory item | `ai_draft_human_verified` | verify the actor and its aliases, then mask a whole advisory | 8 / 25 | 15 |
| t18 advisory item | `ai_draft_human_verified` | verify 15 to 30 technique claims against cited sentences | 20 / 45 | 30 |

Tokens per item per judge, estimated as characters divided by 4. Prompt lengths are measured from the frozen files; output budgets are assumptions.
- t15 ATT&CK item: prompt mean 1,540 characters for a bundle and 777 for a description, so about 390 or 195 tokens. Rubric about 400 tokens, gold and aliases about 100. Input about 900 tokens. Output about 300 tokens plus about 1,000 reasoning, so 1,300. For two judges, 1,800 in and 2,600 out.
- t18 ATT&CK dossier: prompt mean 4,965 characters, about 1,240 tokens. Rubric about 400, gold claims about 200. Input about 1,850. Output 1,300. For two judges, 3,700 in and 2,600 out.
- Advisory: body after removing page chrome, mean 14,024 tokens (min 4,728, max 36,939, 14 advisories dated by publication). Numbered sentences add about 5%, instructions about 600.
  - t15 adds a list of the 178 ATT&CK group names (about 2,000), for about 17,300 in and 2,400 out (400 answer and evidence, 2,000 reasoning).
  - t18: about 15,300 in and 3,800 out (about 20 claims at 40 tokens, 3,000 reasoning).
  - Two judges double both.
- `source_original` items need no AI label. The judge pass is optional and only flags leaks.

## Risks

- Name leakage. 28 of the 258 frozen t15 items name software that only the answer group uses (17 descriptions, 11 bundles); t15 reports this in `unique_software_mentioned` but does not mask it. The 6 campaign bundles name none. Software bundles are about such software, so masking must cover software names and aliases, and any other unique tool in the sentence. G1049 AppleJeus is named after its malware. Infrastructure, victim names and dates are not masked in any kind and need the person's check.
- ATT&CK text reused from training. No post-cutoff sentence was found verbatim in training. 2 of 2,445 post-cutoff relationships share a sentence with pre-cutoff ATT&CK text. Descriptions are not time-held-out. Paraphrases are not caught by this check.
- Dates. In 20.1 every group (178) and campaign (57) has `modified` on or after the cutoff, so `attack_modified` is not a usable time basis. New items use `attack_created` of the relationship, as the generators do.
- Renames and merges. There were no renames and no new `revoked-by` relationships between 17.1 and 20.1. 10 groups gained aliases, for example Mustang Panda (+12, including UNC6384 and TWILL TYPHOON), Kimsuky (+2) and APT-C-36 (+3). The scorer and masks use 20.1, so new aliases are masked and accepted. A model that answers with an alias added after its cutoff is still scored correct.
- Joint advisory licences. 13 of the 19 post-cutoff CISA advisories are `joint_review_needed` or `third_party`. IC3 PDFs were not fetched, so their co-sealers are unknown.
- Concentration. New t15 software bundles come from 17 groups and new t18 dossiers from 14 groups plus 8 campaigns. Scores need a cluster bootstrap by group.
- New ATT&CK objects can describe old events. C0057 (3CX, first_seen 2022-11), C0060 (Operation AkaiRyū, 2024-06) and C0061 (Operation Digital Eye, 2024-06) were created after the cutoff, and their names are in mid-training and the web seeds. Some post-cutoff relationships cite pre-cutoff advisories that are in training (AA20-239A, AA23-320A). Creation date alone does not establish novelty.

## Recommendation

Go, with ATT&CK only and under the content-level rule; no-go for advisory-derived items.

- t15: add software bundles as a new item kind (masking extended to software) and 1 bundle at `MIN_BUNDLE=3`.
  - If software names count as content, as campaign names do here, use the 61 bundles rebuilt from new, unseen software. That is 320 with the frozen 258, and the time-held-out part grows from 80 to 142 bundles.
  - If only sentences count, use all 107. That is 366, with 188 time-held-out bundles.
  - Either way the time-held-out part passes the 100-item bar on its own.
  - Leave out the 6 campaign bundles and 2 campaign descriptions: they fit the format but fail the content reading, because both campaigns describe pre-cutoff events.
- t18: add 35 group dossiers (31 extra dossiers and 4 at threshold 2; existing format) and the 5 campaign dossiers that pass, or 16 with several per campaign (prompt change). That is 60 to 71 dossiers on 29 targets, below 100, so t18 stays inside its family.
- Labelling: about 3 minutes per item for a person, about 5 hours for the 102 new items at the lower count and 8 hours for the 159 at the upper count. No AI label is needed. An optional leak-check judge costs about 1,800 (t15) or 3,700 (t18) input tokens and 2,600 output tokens per item, for two judges.
- If the user picks the strict rule as counted, Track B has no survivors and the frozen t15 and t18 tests fail the same rule. With false-positive ID hits removed, it keeps 19 software bundles and 2 dossiers for 3 groups that models cannot know.
- Before the strict-rule decision, check the join for ID false positives. Bare IDs of objects ATT&CK created after the cutoff (G1050, G1056, C0057 to C0064) hit guest IDs and model reasoning that lists IDs.
- For the subject inventory's post-cutoff question: the mid-training v2 seeds carry titles and IDs of post-cutoff CISA advisories through page links (10 rows in each seed file, 2 rows in the final `v2d` corpus).
