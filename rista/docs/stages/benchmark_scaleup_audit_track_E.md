# Benchmark scale-up audit, Track E (t07, t08, t09), Phase 1

Date: Dec 10 2026. Cutoff 2025-07-01. No API spend, no model labels, no GPU.

## Result

- Other repositories alone, the scope the track was set up for: 136 KQL candidates on listed licences (152 with BSD-3), 125 of them from repositories where every query file is post-cutoff, so their dates say little about age. 28 SPL and 25 procedure candidates.
- t07 (KQL): go only if more items are wanted. The unused `Hunting Queries` folders of Azure-Sentinel (MIT, an existing pinned source) give 381 unique post-cutoff candidates with source technique tags, in addition to the 136.
- t08 (SPL): no-go on what was counted: 28 candidates, all from one repository. Conditional on the licence and quality decisions below (anvilogic armory not counted, df00tech left out).
- t09 (procedures): no-go on what was counted: 25 candidates (MITRE Caldera stockpile). Conditional in the same way (LOLBAS not counted).
- Priority: low. The three tasks already have 576, 443 and 384 test items, above the target of 300.
- Subject check: pending for every row (`subject_inventory/READY` was absent when the counts finished). Stage 3 decontamination against the public benchmarks and training sets has not been run.

The brief assumes the existing repositories already gave everything post-cutoff. That holds for the folders t07 reads (`Detections/`, `Solutions/*/Analytic Rules/`), not for `Hunting Queries/` and `Solutions/*/Hunting Queries/`, which the sparse checkout and the loader leave out.

## Sources that give candidates

"Post" is query files first committed on or after 2025-07-01. "Kept" is after requiring 1 to 3 technique tags that resolve in the pinned ATT&CK catalog and a query in the task's language, then removing duplicates of frozen t07 to t09 items and of other candidates. "Text allowed" means redistribution of the rule text under a licence on the docs/06 list.

| Source | Licence, text allowed | Task | Post | Kept | After subject check | Fit | Label min per item | Tokens, two judges (in / out) | Risks |
|---|---|---|---|---|---|---|---|---|---|
| [Azure/Azure-Sentinel](https://github.com/Azure/Azure-Sentinel) hunting queries, pin 8edae659 | MIT, yes | t07 | 608 | 381 | pending | Same YAML fields as t07 (`id`, `name`, `description`, `query`, `relevantTechniques`) and same scorer. The system prompt says "analytic rule" | about 2 | 2,000 / 1,600 | 58 names contain a reporting word (trend, top, summary, volume, total, count, report). T1566 is the first tag of 102 of 381. 185 removed as copies or look-alikes of another candidate (same ID, or half of the 13-token grams shared), many between `Hunting Queries/` and `Solutions/` |
| [a2awais/Threat-Hunting](https://github.com/a2awais/Threat-Hunting) | MIT, yes | t07 | 104 | 75 | pending | Tag in header comment and file name; title and query need extraction | about 2 | 2,000 / 1,600 | One author, repository created Aug 2025, tag quality unknown. Technique name is in the text of 66 |
| [ridgelinecyberdefence/Enterprise-Detection-Engineering](https://github.com/ridgelinecyberdefence/Enterprise-Detection-Engineering) | Apache-2.0, yes | t07, t08 | 180 | 31 and 28 | pending | Markdown with an ATT&CK section and `kql` / `spl` blocks | about 2 | 2,000 / 1,600 (t07), 1,240 / 1,600 (t08) | Training material by one vendor. The same file can give a KQL and an SPL item with one tag |
| [NVISOsecurity/Detection-and-Hunting-Queries](https://github.com/NVISOsecurity/Detection-and-Hunting-Queries) | MIT, yes | t07 | 19 | 12 | pending | Markdown, ATT&CK section | about 2 | 2,000 / 1,600 | Small |
| [alexverboon/Hunting-Queries-Detection-Rules](https://github.com/alexverboon/Hunting-Queries-Detection-Rules) | MIT, yes | t07 | 64 | 11 | pending | Markdown, `mitre` front matter or section | about 2 | 2,000 / 1,600 | 51 post files untagged |
| [azurebeard/kql-library](https://github.com/azurebeard/kql-library) | MIT, yes | t07 | 9 | 6 | pending | Header comment tag | about 2 | 2,000 / 1,600 | Small, young repository |
| [Aamir-Muhammad/KQL-Queries](https://github.com/Aamir-Muhammad/KQL-Queries) | MIT, yes | t07 | 17 | 1 | pending | Header comment tag | about 2 | 2,000 / 1,600 | 14 untagged |
| [Bert-JanP/Hunting-Queries-Detection-Rules](https://github.com/Bert-JanP/Hunting-Queries-Detection-Rules) | BSD-3-Clause, not on the docs/06 list: user decision | t07 | 46 | 16 | pending | Markdown, ATT&CK section | about 2 | 2,000 / 1,600 | Popular repository, high chance of being in web text |
| [mitre/stockpile](https://github.com/mitre/stockpile) abilities | Apache-2.0, yes | t09 | 49 | 25 | pending | `name`, `description`, executor, command, `technique.attack_id`; same scorer | about 2 | 1,300 / 1,600 | 12 of 37 tagged abilities duplicate frozen t09 commands (6 exact, split not recorded; 6 near twins of train). Short commands only match exactly, so more near copies may remain |

Not on the docs/06 list means the licence permits redistribution (with its own conditions) but the list does not name it: BSD-3-Clause, Unlicense, GPL-3.0 and Elastic License 2.0. Each needs a user decision before use, even test-only. Among counted sources only Bert-JanP's 16 candidates depend on it; they are in `candidates.jsonl` with `notes: licence pending_BSD-3`. Two off-list collections were not cloned or counted: anvilogic-forge/armory (GPL-3.0, 1,898 detection YAML files; query language, tags and dates not checked) and LOLBAS-Project/LOLBAS (GPL-3.0, command entries in YAML; tags and dates not checked). Counting them needs a further download approval.

Label source is `source_original` for all rows: the gold is the rule's own tag.

## Sources with no candidates

| Source | Licence | Why |
|---|---|---|
| FalconForceTeam/FalconFriday | BSD-3-Clause | 1 tagged post-cutoff file was dropped by the extraction filter (its code fence is labelled `C`); not in `candidates.jsonl` |
| Cyb3r-Monk/Threat-Hunting-and-Detection, SlimKQL/Hunting-Queries-Detection-Rules | BSD-3-Clause | No technique ID in the new files. SlimKQL's LICENSE names another repository's author, so its provenance is also unclear |
| lawndoc/AdvancedHuntingQueries | Unlicense (not on the list) | 1 post file, untagged |
| cyb3rmik3/KQL-threat-hunting-queries, gh-andrem/DefenderXDR-AdvancedHunting-KQL, samikroy/ms-defender-scout, lorisAmbrozzo/KQL-Queries | MIT | No technique ID found in the new files |
| reprise99/Sentinel-Queries, francoisfried/Defender-Advanced-Hunting-Queries | MIT | No query file first committed after the cutoff |
| west-wind/Threat-Hunting-With-Splunk | MIT | 1 post file, untagged |
| microsoft/Microsoft-365-Defender-Hunting-Queries | MIT | Archived, last push 2022 |
| center-for-threat-informed-defense/adversary_emulation_library | Apache-2.0 | Last push 2025-05-28, before the cutoff |
| mitre/emu | Apache-2.0 | Holds no abilities (it builds them from the library above) |
| DataDog/stratus-red-team | Apache-2.0 | ATT&CK tags are tactics; procedures are Go code. Technique-style IDs point to the AWS Threat Technique Catalog |
| anvilogic-forge/armory, LOLBAS-Project/LOLBAS | GPL-3.0 (off list: user decision) | Not counted |
| benscha/KQLAdvancedHunting, f-bader/DefenderAndSentinelQueries, inodee/threathunting-spl | none | Dropped: no licence |
| sandcat-aoc/sandcat-abilities-library | Apache-2.0 stated | Dropped: imports Atomic Red Team and LOLBAS (GPL-3.0) commands |
| SigmaHQ and conversions of it | DRL 1.1 | Not counted: test-only and used by t10 and t11 |

## Licence passes but left out on quality

These are not in `candidates.jsonl`. The reasons are a judgement from the repository layout and README, not a verified fact about how the rules were written.

| Source | Licence | Post items with usable tags | Why left out |
|---|---|---|---|
| [df00tech/mitre-attack-detections](https://github.com/df00tech/mitre-attack-detections) | MIT | 890 KQL, 890 SPL | One entry per technique ID, apparently written from the ID. The tag is the writing target rather than an analyst's label, and items would test the generator's style |
| [ThreatDefence/agentic-attack-detections](https://github.com/ThreatDefence/agentic-attack-detections) | MIT | 256 KQL | Created Nov 2026, built around AI attack framework fingerprints, many rules per template. Narrow subject |

## Other rule languages (new task, not counted toward t07 to t09)

| Source | Language | Licence | Post items with 1 to 3 technique IDs |
|---|---|---|---|
| chronicle/detection-rules | YARA-L | Apache-2.0 | 68 (of 953 files) |
| ByteRay-Labs/Query-Hub | CrowdStrike CQL | MIT | 93 (repository created 2025-06-27, so dates say little) |
| panther-labs/panther-analysis | Python | Apache-2.0 | not counted |
| elastic/detection-rules | EQL, ES\|QL, Kuery | Elastic License 2.0 (off list: user decision) | not counted |

## Label effort and judge tokens

Existing t07 to t09 use source tags without a judge. For these candidates a two-judge tag check plus a human decision is recommended, because hunting query tags are broad and the third-party repositories have a single author each.

- Human: 1 minute for a quick accept (`ai_agree`, assumed 65%), 4 minutes for a full review (35%), about 2 minutes per item. Both shares are assumptions; the pilot would measure them.
- Tokens per item per judge call: input is item characters divided by 4, plus an assumed 500 for instructions; output including reasoning is assumed at 800.

| Task | Mean item characters (capped at 6,000) | Input per judge | Two judges, input and output |
|---|---|---|---|
| t07 | 1,988 | about 1,000 | about 2,000 and 1,600 |
| t08 | 462 | about 620 | about 1,240 and 1,600 |
| t09 | 618 | about 650 | about 1,300 and 1,600 |

## Item ceiling

| Task | Candidates before subject check | Realistic ceiling |
|---|---|---|
| t07 | 517 on listed licences, 533 with BSD-3 | 250 to 320 from Azure hunting alone (381 less 58 reporting names, less up to 20% assumed review rejections); about 100 more if the other repositories are accepted |
| t08 | 28 | under 30 |
| t09 | 25 | under 25 |

The ceilings are estimates. The reporting count is a word match on rule names, and rejection rates are not measured.

## Method

1. Licence: one keyless GitHub API call per repository and its LICENSE file. Discovery used the GitHub repository search and three web searches with generic queries.
2. Dates: for each current file, the oldest of its path and exact-rename history, the same blob anywhere in history, and the same file name anywhere in history (`date_basis: first_commit`). Azure-Sentinel history came from the pinned clone with transports disabled, so nothing was written to it.
3. Tags: `relevantTechniques`, `technique.attack_id`, or the author's ATT&CK section, front matter, table, header comment or file name. Same resolution as the t07 loader, at most 3 techniques.
4. Duplicates: same rule ID, same normalised query, or at least half of a candidate's 13-token grams in one frozen item (train, dev or test) or one earlier candidate. Of the Azure hunting queries, 2 share an ID with t07 and 9 are near twins (6 of test, 3 of train).

Limits:

- A file renamed and edited in one commit, under a new name, looks new. The contents of pre-cutoff Azure hunting queries were not fetched, so a lightly edited copy of an old hunting query is not detected. Fetching them is a Phase 2 check.
- In a repository created after the cutoff, the first commit does not show when the rule was written.
- The subject check matches rule IDs, CVE IDs and paths. Rule names are not in `subject.strings`, so a candidate without a UUID or CVE will pass it by construction and depends on the text decontamination.
- A builder is needed: t07 reads only analytic rules, and the markdown sources need extraction. Existing masking of technique IDs applies; header comments and file names carry IDs.

## Files

Under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_E/`:

- `candidates.jsonl` (586 rows: t07 533, t08 28, t09 25; keys and dates only)
- `run2/summary.json` (counts per source, drops by reason, technique spread); `run1/` is superseded (it counted every Ridgeline file as KQL)
- `scripts/count_candidates.py`, `scripts/run.sh` (srun, `prod`, 4 CPUs), `scripts/fetch_meta.sh`, `scripts/clone_small.sh`, `scripts/fetch_azure.sh`
- `fetched_20261210/` (API responses, LICENSE files, blobless clones, 608 Azure hunting files; `urls.log` has URL and fetch time)

Downloads: 50 MB of git packs, 3.3 MB of Azure YAML, plus API and LICENSE files, slightly above the approved total of about 50 MB. The checked-out clones take 285 MB on disk.
