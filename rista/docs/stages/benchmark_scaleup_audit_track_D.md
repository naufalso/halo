# Benchmark scale-up audit, track D (t19 Sigma rule writing)

Phase 1 audit, Dec 10 2026. No API spend, no logs downloaded, no frozen file changed. Cutoff 2025-07-01.

## Result

- t19 has 53 test items. A rerun of the generator gives the same 53 item source IDs.
- The pinned sources hold 459 detections with `creation_date` on or after the cutoff. 458 of them list an attack log that is in the attack_data pin.
- With the item format and scorer unchanged, the realistic ceiling is about 72 to 79 items and the hard maximum is 89.
- With new Windows log categories (generator change, same scorer), the realistic ceiling is about 120 and the hard maximum is about 170. Most of that second step needs more logs.
- A target of 300 is not reachable in t19. The 271 post-cutoff detections without a Windows log would be a new task.
- Recommendation: go, small. Take the 4 free items and AI-translate the supported Sysmon pool. Treat new log categories as a separate decision.

## Sources

| Source | URL and pin | Licence, item text redistribution | Dated 2025-07-01 or later | Single-event filter, no lookup | Survive subject check | Fit | Label minutes per item | Tokens per item, two judges (in / out) | Risks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Splunk detections, translatable today | github.com/splunk/security_content@85fc433, github.com/splunk/attack_data@282ddc7 | Apache-2.0, allowed with notice | 59 (53 in test, 4 free, 2 need a log) | 59 | pending | existing format and scorer | 3 (spot check) | 13k / 5k | adding logs changes the normal sample of rebuilt items |
| 2. Splunk detections, same log categories, not translatable today | same | same | 39 | 26 | pending | existing format and scorer, gold needs an AI translator | about 8 | 13k / 5k, plus 3.6k / 3k for the draft | drafts that match the test log but not the SPL |
| 3. Splunk detections, other Windows log categories | same | same | 89: 33 other Sysmon IDs, 15 PowerShell, 34 Security, 7 other | 82: 28, 15, 32, 7 | pending | new log source in the generator, same scorer | about 10 | 13k / 5k, plus 3.6k / 3k for the draft | needs more attack and normal logs |
| 4. Splunk detections, no Windows log | same | same | 271 | not assessed | pending | new task | not estimated | not estimated | new prompts, field maps, normal pools |
| 5. Atomic Red Team tests | github.com/redcanaryco/atomic-red-team@a0e3f9b | MIT, allowed with notice | 384 (228 Windows) | not applicable | pending | no logs, so no item | not estimated | not estimated | needs a Windows lab |

Row 3 is grouped by the log channel of the test data and the Sysmon event IDs the detection declares. The "single-event" and "lookup" flags come from a regular expression over the SPL, not from a review.

### Reading candidates.jsonl

`candidates.jsonl` has 842 rows: 458 detections (every post-cutoff one with a test log) and 384 Atomic tests. `notes` holds the tier and the shape. The log group and lookup flag are in `windows_not_built_classes.json`, keyed by detection ID (`candidate_id` without `sc:`).

| Table row | Filter |
| --- | --- |
| 1 | tier A (the existing 53) or tier C (6) |
| 2 | tier B and group `sysmon_supported_category` |
| 3 | tier B, D or E, any other group |
| 4 | tier N |
| 5 | source `atomic_red_team` |

- New items under the unchanged format come from tier C (6) and from row 2 with shape `single_event_filter_likely` and `lookup` false (26), plus up to 4 with a lookup.
- `in_frozen_split` refers to t19 only. 390 detections that are not t19 items are t08 test, and all 384 Atomic tests are t09 test. Both are in `notes`.
- The 6 tier C rows say `ai_draft_human_verified`, but their gold would come from the deterministic translator, as for tier A.

## 1. Splunk detections

### Dating and translation

- t19 dates a detection by its YAML `creation_date`, which also sets the split. It does not use git history. t08 uses the same key and date.
- `candidates.jsonl` uses the first commit that added the file path (`date_basis: first_commit`) and keeps `creation_date` in `notes`.
- No post-cutoff `creation_date` has a first commit before the cutoff. 25 differ by more than 30 days. 65 detections with a pre-cutoff `creation_date` were first committed after the cutoff. They stay train or dev by the split rule and are not candidates. A renamed file looks like a new file in this method.
- Translation is deterministic. `t19.py` accepts a `tstats` search on `Endpoint.Processes`, `Endpoint.Registry` or `Endpoint.Filesystem` whose WHERE clause is a plain boolean filter, expands macros, and emits Sigma. It rejects anything that filters or enriches after the WHERE clause.
- The generator then requires that the gold rule matches an event in the detection's own test log, fires on at most 10% of the normal candidates, and scores 1.0.

### Funnel (post-cutoff)

| Step | Count |
| --- | ---: |
| All detections in the pin | 2,239 |
| `creation_date` on or after 2025-07-01 | 459 |
| endpoint folder 296, application 96, network 33, web 23, cloud 11 | |
| With a test attack log in the attack_data pin | 458 |
| With at least one such log downloaded | 107 |
| Production endpoint detections | 294 |
| of which with a Sysmon test log | 130 |
| of which translatable | 59 |
| Built (equals the frozen test) | 53 |

The 71 production endpoint detections with a Sysmon log that do not translate: 46 are not an Endpoint data model search; 23 have a command after the data model search (`eval` 8, `where` 3, `regex` 3, `inputlookup` 3, `rex` 2, `join` 2, `search` 1, `stats` 1); 1 uses an unsupported field and 1 has an IN list the parser rejects.

### The 6 translatable but not built

- 4 have their log on disk, but the attack_data descriptor labels the file as PowerShell or Security although it also holds Sysmon events. Accepting those files by content builds all 4 (57 test items). This is a generator change with no download and no new label.
- 2 need logs that were not downloaded (`prestige_ransomware/sysmon.log` 22.9 MB, `local_llms/sysmon_local_llms.log` 31.2 MB). The two together are over 50 MB, so they need approval.

### AI translator pool (format unchanged)

- 39 detections have a Sysmon test log and use only process, file or registry events (EventID 1, 11, 12, 13, 14).
- 9 look like threshold or correlation logic, which one Sigma rule over single events cannot state. 4 more use a lookup table that is not in the sparse checkout. 26 remain.
- 10 of the 26 have a local log with the needed event type. The other 16 need logs that are not on disk, or may turn out unusable. The missing files of this group, apart from the 2 large ones above, are about 0.4 MB (15 files).
- Assumed pass rate through execution checks and human review: 50% to 75%, so 13 to 20 items. This rate is a guess until a pilot.
- Ceiling: 53 + 4 + up to 2 + 13 to 20 is about 72 to 79. Hard maximum 53 + 6 + 30 (lookups included) = 89.

### Other Windows log categories (same scorer, generator change)

The scorer matches any flat event dictionary and compares `logsource` and the technique tag with the item. It does not need to change. The generator would need a new converter, log source, prompt field list and system prompt per category.

| Group | Single-event, no lookup | With a local log holding the event | Missing logs |
| --- | ---: | ---: | ---: |
| Sysmon image load, network, DNS, pipe, file delete and others | 28 | 6 | 20 files, 145 MB |
| PowerShell 4104 | 15 | 3 | 12 files, 0.1 MB |
| Security channel (4688, 4663, 5136 and others) | 32 | 3 | 26 files, 0.2 MB |
| Other Windows channels (System, Defender, AppX) | 7 | 0 | 4 files, 2.5 MB |

The union of missing Windows logs for all single-event groups, including the supported one, is 75 files and 203 MB. Sizes come from the LFS pointer files.

### Newer upstream commits

Checked with `git ls-remote` and the GitHub compare API on Dec 10 2026.

- security_content is 3 commits ahead (`4c763fe`): 3 new detections, all Linux auditd. They add 0 items to t19 as it is. No existing detection changed.
- attack_data is 9 commits ahead (`6bb3c1b`): Linux auditd datasets, one kernel log and an `artex` set with 3 Windows Sysmon logs. It adds no t19 item. The Sysmon logs would only add to the normal pool.
- 24 pull requests are open on security_content. They are not merged and are not counted.
- Growth: about 27 post-cutoff detections are created per month, of which about 3 per month have been translatable with a Sysmon log. Waiting adds items slowly.

## 2. Atomic Red Team

- 384 tests were added on or after 2025-07-01. 228 run on Windows: 178 PowerShell, 49 command prompt, 1 manual. 117 need elevation and 57 have dependencies.
- The pin equals upstream `master`.
- All 384 are already t09 test items.
- Atomic tests ship no logs. No Windows test GUID appears in an attack_data descriptor. For 11 Windows tests a command fragment of 30 characters or more appears in a local Sysmon command line. That is not evidence that the test produced the log.
- Getting logs means running the tests on an instrumented Windows machine with Sysmon (for example with Invoke-AtomicRedTeam). We have no such lab, and running them on the shared cluster is not an option. Matching to attack_data by technique alone would not show that a log holds the test's behaviour (100 of 228 share a technique with a local Sysmon log).
- Each item would also need a gold rule written from nothing, since there is no source detection.
- No-go for this phase. The ceiling from this source is 0 without a lab.

## 3. Normal logs

- The normal pool is every downloaded attack_data Sysmon log. For one item, normal events come from logs of other parent techniques, in the same category, that the gold rule does not match. 40% of the candidates are hard negatives. Test items have no date filter on the pool.
- Every one of the 53 test items has the full 500 normal events. Across the items, 11,033 of the 26,500 are distinct.
- Distinct events in the pool after field trimming: process creation 4,721, file 8,728, registry 12,294. New items can be built in these categories without more logs, but they reuse the same events. 37 process creation items already take 500 each from 4,721, so more items add little variety in the normal set.
- For new categories, local raw counts are: image load 56,637, network 33,733, process access 245,261, DNS 2,325, pipe events about 2,000, remote thread 64, PowerShell 4104 only 21, Security 4688 302, Security 4663 0. PowerShell and Security need more normal logs before items can be built. This reflects the download, which was chosen for Sysmon: attack_data descriptors list 82 PowerShell and 193 Security log entries against 626 Sysmon entries.
- These are other attacks' logs, not benign activity. The false alarm term measures separation from other attack traffic.
- A rebuild with more logs on disk changes the pool and so the sampled normal events of existing items. New items should be added without regenerating the frozen 53.

## 4. Fit

- Unchanged format and scorer: the 59 translatable detections and the AI-translated pool of up to 30.
- Same scorer, generator change: the other Windows categories.
- New task: Linux, network, cloud and application detections (271).
- Existing items have few attack events: median 1, and 38 of 53 have 1 or 2. The attack match share is close to all or nothing for those. New items from the same source will look the same.

## 5. Label effort and tokens

- Today the translation, event labelling and acceptance checks are fully automatic. The generator has no human review step.
- For an AI-translated item a person checks that the rule states the same logic as the SPL, that the matched attack events show the named behaviour, that the normal events the gold rule matched, which the generator drops, are not signs that the rule is too broad, and that the prompt hint does not give away the strings.
- Assumed minutes: quick accept 4 (`ai_agree`, 60% share), full review 15 (`ai_disagree`, 40%), about 8.4 on average. About 10 for a new log category. These are estimates, not measurements.
- For about 25 AI-translated items that is 3.5 to 4 hours of review.
- Token estimate, characters divided by 4. Draft call: instructions about 1,500 characters, SPL with macros 1,310 on average, description 563, up to 20 attack events of 544 each, so about 3.6k input tokens; output is a rule of about 220 tokens plus an assumed 3k of reasoning. Judge call: the same plus the gold rule (877 characters) and 20 normal events, about 6.5k input and 2.5k output with reasoning. Two judges: about 13k input and 5k output per item.

## Subject check

Pending. `audit/subject_inventory/READY` did not exist when this audit finished. `subject.strings` holds the detection ID and name, or the Atomic GUID.

## Method and files

All under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_D/`.

- `scripts/audit_t19.py`: funnel with the generator's own functions, dates, normal pool, token inputs, Atomic counts, `candidates.jsonl`. Writes `summary.json`, `detections_post_cutoff.jsonl`, `atomic_post_cutoff.jsonl`.
- `scripts/audit_t19_categories.py`: log categories of the detections not built. Writes `summary_categories.json`, `windows_not_built_classes.json`.
- `scripts/audit_t19_mislabelled.py`: the 4 mislabelled logs. Writes `summary_mislabelled.json`.
- `sc_first_commit.txt`: `git log --diff-filter=A --no-renames` over `detections/`.
- `missing_log_sizes.tsv`, `missing_by_group.tsv`: sizes of logs not on disk.
- `fetched_2026-12-10/`: ls-remote output, compare API replies, the 3 new detections, the `artex` descriptor, open pull request list, `urls.txt`.

Each script ran with `srun --account=$SLURM_ACCOUNT --partition=prod --cpus-per-task=4 --mem=32G` with `PYTHONPATH=src`.
