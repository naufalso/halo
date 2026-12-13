# Benchmark scale-up Phase 2 and 3, task D: Sigma rule writing (t19)

Dec 10 2026. Branch `naufalso/bsu2-track-d`. Outputs under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/track_D/` (paths below are relative to it). Judge outputs and these items are benchmark test data only, never training data.

## Result

Sigma rule writing (t19) goes from 53 to 120 test items before human review.

| | Items | Label |
| --- | ---: | --- |
| Frozen | 53 | source |
| New, translated by the t19 translator | 6 | source |
| New, AI-translated, existing categories | 23 | pending human review |
| New, AI-translated, new Windows categories | 38 | pending human review |

- All 67 new gold rules score 1.0 with the t19 scorer, and the kit assembler accepts them with the frozen 53. No new detection appears in a frozen train, dev or test file.
- The floor of 100 holds if people reject no more than 20 of the 67. The upper target of 200 cannot be reached from this source.
- The fidelity vote said yes in all 62 parsed votes of the first run, so it does not discriminate and human review is the real check. Over all 183 votes: 180 yes, 2 no, 1 unparsed. V1 also wrote the drafts.

## Steps and approvals

| Step | What | Approved by |
| --- | --- | --- |
| Task | generator change, 54 MB download, AI translation | brief |
| Re-run | second log download (15 files) and one pilot re-run | orchestrator, msg_7fa4f717479d |
| A | 4 lookup detections and 10 Security-channel detections | msg_5d791e170dd9 |
| B1 | Sysmon image load, network, DNS, process access | msg_569c5a376b75 |
| B2 | PowerShell 4104 and Security events | msg_956ff834733d, conditional |
| Anchors | 9 more blind anchors from the later AI items | orchestrator, task_cd86ab428e74 |

## Generator and pipeline changes

All are off by default. With the defaults the frozen train, dev and test files (366, 15, 53 items) rebuild byte for byte; `tests/test_t19.py` checks this.

- `content_channel`: use a detection's own Sysmon test log when the attack_data descriptor gives it another channel.
- `any_declared_source`: also use test logs the detection declares with another source.
- `extra_log_roots`, `drafts`, `only_ids`: downloaded logs and drafted rules, with the same item checks.
- `extra_categories` (`src/cybercti/data/t19_categories.py`): `image_load`, `network_connection`, `dns_query`, `process_access`, `ps_script` and `security_4688`. For the last two the item's system prompt says "event field names" where the frozen prompt says "Sysmon field names".
- `src/cybercti/data/t19_ai.py` and `scripts/bsu2_track_d.py`: prompts, draft checks, evidence check, build and export. Lookup detections see their lookup table in the search excerpt.
- `configs/benchmark_scaleup_judges.yaml`: Track D Baseten sub-cap 3 to 6 USD, taken from the reserve (msg_5d791e170dd9).

## Counts

Every candidate sent to the subject gate passed it, and every built item passed the full gate. The 22 Security candidates left out by the pool minimum were not sent.

| Step | Candidates | Drafted | Built and in the test file |
| --- | ---: | ---: | ---: |
| Generator change, source labelled | 4 | none | 4 |
| Download, source labelled | 2 | none | 2 |
| AI-translated, first run | 26 | 26 | 21 |
| A, lookup detections | 4 | 4 | 2 |
| A, Security-channel detections | 10 | 0 | 0, moved to B2 |
| B1 | 19 | 18 | 16 |
| B2 | 25 | 24 | 22 |

New categories:

| Category | Candidates | Built | Dropped |
| --- | ---: | ---: | --- |
| image_load | 8 | 7 | 1 rule matched no event |
| network_connection | 5 | 5 | |
| dns_query | 4 | 2 | 1 rule matched no event, 1 not an endpoint detection |
| process_access | 2 | 2 | |
| ps_script | 15 | 13 | 2 rules matched no event |
| security_4688 | 10 | 9 | 1 log holds no 4688 event |
| Other Security event codes | 22 | 0 | normal pool under the minimum |

- In the existing categories, 7 drafts were refused by the drafter as not expressible (they compare two fields or correlate events). No rule that failed was repaired.
- No item was held for a split or majority no vote.
- Option A for the Security-channel detections: their logs hold some Sysmon events, but these are unrelated activity, so no rule matched. Their attack events are only in the Security log, so all 10 are B2 candidates through 4688. My Phase 1 report and my first feasibility note were wrong to expect items from the Sysmon events.
- Subject block: detection ID and name, plus post-cutoff CVE IDs. Older CVEs that a detection only mentions are not treated as its subject.

## Normal pool minimum for new categories

A rule that matches every event of a category scores 0.2 whatever the pool size, so that test cannot size a pool. The minimum comes from broad rules instead: a rule that fires on 1% of normal behaviour misses all N normal events with probability 0.99^N, under 5% only from N = 299. So every new-category item has at least 300 normal events, each a distinct behaviour; all 38 have 500. Rules files: `b1_rules.md`, `b1_rules_note.md`, `b2_rules.md`.

| Category | Distinct normal behaviours available |
| --- | ---: |
| network_connection | 4,451 |
| image_load | 3,443 |
| security_4688 | 3,378 |
| process_access | 3,373 |
| ps_script | 1,841 |
| dns_query | 684 |
| Other Security codes | 173 or fewer |

Limits of these items:

- The normal events come from attack-range logs of other techniques, not from ordinary hosts, so a broad rule is more likely to escape than the formula says.
- Hard negatives are scarce: all 13 PowerShell items and 5 of 7 image load items have none. A rule keyed on one DLL name or one script string may score 1.0.
- PowerShell script text is matched on its first 2,048 characters.

## Pilots and runs against the bars

The bars are those of `pilot_rules.md`. The first pilot failed on parse failures (3 of 37, 8.1%) and evidence (21 of 27, 77.8%): V3 ran out of output at 8,192 tokens and the quote check rejected a real 7 character rule line. The orchestrator approved one re-run under `pilot_rules_v2.md` (V3 at 32,768 tokens, whole short lines count); the v1 votes are kept.

| Run | Calls | Parse failures | Evidence ok | Translation | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Pilot v1 | 37 | 8.1% | 77.8% | 9 of 10 | fail |
| Pilot v2 | 37 | 0% | 96.3% | 9 of 10 | pass |
| Scale | 52 | 1.9% | 97.2% | 12 of 16 | pass |
| A | 10 | 0% | 100% | 2 of 4 | pass |
| B1 pilot | 29 | 0% | 100% | 7 of 8 | pass |
| B1 scale | 37 | 0% | 100% | 9 of 10 | pass |
| B2 pilot | 32 | 0% | 100% | 8 of 8 | pass |
| B2 scale | 58 | 0% | 90.5% (38 of 42) | 14 of 16 | pass |

API errors were 0 in every run and every call returned usage. Meta refused no prompt, so muse-spark-1.3 stayed in V2. In B2 scale one more vote without usable evidence would have failed the bar.

Counted fidelity votes: 183, parsed 182 (99.5%), evidence ok 177 (96.7%). Agreement over 61 AI items: 58 unanimous (95%), 3 two of three (5%), 0 split.

## Normal events the gold rule matches

As for the frozen items, the generator removes normal candidates that the gold rule matches (at most 10% of candidates) before it keeps 500. Six new items had such matches: `3ffbd4d4` (17), `10c3850e` (12), `26f86252` (5), `d7369bf5` (4), `64d5263e` (2), `c2998141` (1). A person should check that these are not signs of a rule that is too broad.

## Items to look at twice

- `f52b55ce` (Rundll32 with non-standard file extension): entered on two yes votes; V3 reached 65,536 output tokens without an answer.
- `d6dc231e` (outbound connection to a social media domain): V2 said no, because the rule uses `Initiated: 'true'` for the search's `direction = outbound`.
- `6962e59a` (PowerShell browser cache access): V2 said no, because the rule allows any character in `cache_data`. In the search's `like()` the underscore is a wildcard, while an earlier filter in the same search writes it literally.

## Downloads

Each folder has `fetch_log.jsonl` with URL, commit, size and sha256; all files verified.

| Folder | Files | Size | Content |
| --- | ---: | --- | --- |
| `fetched_2026-12-10` | 2 | 56.7 MB | the approved logs |
| `fetched_2026-12-10_b` | 15 | 442 KB | test logs of the first AI run |
| `fetched_2026-12-10_c` | 11 | 50 KB | A test logs |
| `fetched_2026-12-10_c_lookups` | 8 | 54 KB | A lookup tables (security_content) |
| `fetched_2026-12-10_d` | 12 | 279 KB | B1 test logs |
| `fetched_2026-12-10_e` | 267 | 114.6 MB | PowerShell and Security logs for B2 (limit 300 MB) |

## Cost

| Provider | Spent (USD) | Track D sub-cap (USD) |
| --- | ---: | ---: |
| OpenAI | 1.03 | 6 |
| Meta | 1.06 | 6 |
| Baseten | 2.76 | 6 |
| All | 4.85 | |

That is 0.08 USD per AI-translated item in the test file, including 0.59 USD of failed first-pilot votes.

## Paths

- Items: `builds/full3/t19_new_test.jsonl` (67, byte for byte the same as `full2`). `builds/full3/t19_held_not_in_test.jsonl` is empty.
- Review sheets: `review/full3/review_D.xlsx`, `review_D.csv`, `review_D_anchors.csv`.
- Review rows and counted votes: `review/review_rows_full3.jsonl`, `votes/votes_full2.jsonl`. Import filled sheets with this rows file, or anchor flags and sheets will disagree.
- Anchors: `anchors.json` (backup `anchors.json.20261210T185107.prev`), the later draw in `anchors_late_draw/`, script `scripts/draw_late_anchors.py`.
- Superseded: `builds/pilot1`, `builds/full1`, `builds/full2`, `review/pilot1`, `review/full1`, `review/full2`, `votes/votes.jsonl`, `review/review_rows.jsonl`, `review/review_rows_full2.jsonl`, `b1_pilot`. Do not review from `review/full2`: it shows the votes of the 9 new anchors.
- Rules: `pilot_rules.md`, `pilot_rules_v2.md`, `a_rules.md`, `b1_rules.md`, `b1_rules_note.md`, `b2_rules.md`. Verdicts: `*/check_fidelity*.json`.
- Gate results: `gate_subject_*`, `gate_full_*`.
- Checks: `builds/verify_full3.json`. `assemble_check/` holds assembler tests, not provisional builds; nothing was written to `benchmark_v2_provisional/`.

## For people

- Review is about 9 to 10 hours at the Phase 1 estimate (8 to 10 minutes per AI item). It was an estimate, not a measurement.
- Security 4688 convention: a 4688 event has no original file name, parent command line, hash or integrity level, so a condition on one never matches. The drafter and voters were told this. `64d5263e` (PuTTY utilities) and `b2630bb6` (Devtunnels) therefore leave out the search's original-file-name branch; judge them as faithful on 4688 data.
- Blind sample: 30 anchors. The first draw took all 26 candidates of the first AI run, of which 21 were built. 9 more were drawn from the 40 later AI items (seed 20261210, stratified by log source category): PowerShell 2; image load, network, DNS, process access, Security 4688, process creation and file event 1 each. The last two are the lookup items. Some anchors are discussed under "Normal events the gold rule matches" and "Items to look at twice", so label the anchor sheet before reading those two sections.
- `review_D_anchors.csv`: 30 items, judged blind.
- `review_D`: 37 rows, the 6 source items and 31 later AI items with their votes shown. Judge the rule against the search before reading the votes.
- After the sheets are imported, `scripts/bsu2_track_d.py human` turns a yes or no judgment into accept or reject before assembly.
- Not done and not approved: the other Sysmon event IDs (9 candidates) and other Windows channels (7).

## Behavioural cross-check of the AI-translated items (Dec 11)

Part 2, user approved Dec 11 (task_4316ca3787b0). Branch `naufalso/bsu2-srcgt-sigma`. Script `scripts/bsu2_track_d_behavioural.py`. Outputs in `behavioural_v1/` (`results.jsonl`, `summary.json`, `translate/`, `compare_1/`). No item, build or frozen file was changed. Judge outputs are test material, never training data.

### Method

- Second translator: DeepSeek V4 Pro (`deepseek-ai/DeepSeek-V4-Pro-0813`, Baseten), which did not draft. One translation per item, Dec 11, from the stored draft request of the item (`trackD-draft-v1`, with `+lookup` or `+categories` as drafted), JSON mode, reasoning effort medium. One difference from the drafting settings: `max_tokens` 32,768 instead of 8,192 (as in `pilot_rules_v2.md`). A reply that did not parse was re-asked once, as in drafting. GLM-5.3, the fallback, was not needed: no API error or refusal.
- Both rules ran with the t19 matcher on the events the generator evaluates for the item: every event of the category in the attack logs, and every normal candidate before gold hits are removed (a superset of the stored 500). The rebuilt items equal the stored attack events, normal events and gold hit counts.
- Accept: both rules match exactly the same events, in the same log source.
- A new rule that fails the draft checks or does not parse is `translator_failed`. It was not repaired.

### Result

| Outcome | Items |
| --- | ---: |
| accept | 55 |
| disagree | 0 |
| translator_failed | 6 |

| Item | Why the second translation failed |
| --- | --- |
| `a6628e6d`, `d09b66cc` | uses the `cidr` modifier, which the matcher does not support |
| `10c3850e` | field `not Image` |
| `d6dc231e` | `Initiated: true` unquoted (a boolean), which the draft checks refuse; a format error, quick to review |
| `d7ceffc5` | extra `service: sysmon` in the log source; a format error, quick to review |
| `f52b55ce` | no answer: both attempts stopped at the 32,768 output token limit |

Flags, whatever the outcome:

- Gold rule matched normal events: the same 6 items. 5 were accepted (the second rule matches the same normal candidates as the gold rule), `10c3850e` failed.
- Re-gate (`phase2/regate_v5/20261211T044413Z/flags.jsonl`): no Sigma rule writing item fails; 16 are `regate_minor` and stay.
- `track_d_look_twice`: the 3 items of "Items to look at twice". `6962e59a` was accepted, `d6dc231e` and `f52b55ce` failed.

### What an accept is worth

The 0 disagreements are weak evidence, because the events exercise little of each rule. The median accepted gold rule matches 1 distinct event. `scripts/bsu2_track_d_sensitivity.py` removed one condition at a time from each accepted gold rule and ran it on the same events (`behavioural_v1/compare_1/sensitivity.json`):

| Change to the gold rule | Changes tried | No event changes |
| --- | ---: | ---: |
| Remove one alternative value | 377 | 334 (89%) |
| Remove one field that is joined by and | 92 | 60 (65%) |

- 51 of the 55 accepted items have at least one such unseen change, and 9 have no change that the events can see.
- So an accept shows that the two rules agree on the item's own events, which is what the score uses. It does not show that the gold rule expresses all of the Splunk search.
- 20 of the 55 accepted items also have the same set of field and value conditions in both rules (the boolean condition was not compared). The other 35 differ in at least one, possibly only in how the same filter is written, and no event shows a difference.

### Remaining human review

- 6 `translator_failed` items: 0.8 to 1.0 hours at 8 to 10 minutes each.
- With the 5 accepted items whose gold rule matched normal events: 11 items, 1.5 to 1.8 hours.
- Not part of the approved acceptance rule: also reading the accepted items whose conditions differ would be the next step if fidelity to the search, not only to the events, has to be checked. That is at most 35 items, 4.7 to 5.8 hours, including some of the 5 above.

### Cost

DeepSeek V4 Pro, 61 items: 2.98 USD (estimate before the run 2.41 at the mean output length, 4.72 at the 90th percentile). Track D Baseten spend is now 5.74 USD. The orchestrator moved 6 USD of Baseten's Track A sub-cap to Track D: `configs/benchmark_scaleup_judges.yaml` now has A 22 and D 12, provider cap 40 unchanged.
