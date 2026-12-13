# Benchmark scale-up audit, Track A: t01, t02, t03 (CVE to ATT&CK, CTID method)

Phase 1 audit, Dec 10 2026. No API spend, no labelling. Counts come from local sources fetched Dec 4 2026 and from GitHub metadata read on Dec 10 2026.

Outputs (not in git): `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_A/`

- `candidates.jsonl`: 24,378 rows in the shared format (keys and dates only).
- `run2/counts.json`: every count in this file.
- `run2/cna_mix.json`: CNA and vendor mix of the candidate buckets.
- `run2/ctid_absent_reasons.json`: why 35 CTID-mapped CVEs are in no frozen split.
- `run2/cves_*.txt`: CVE ID lists per bucket.
- `fetched_20261210/`: `git ls-remote` and GitHub API listings for the CTID repositories.
- `scripts/`: `track_a_audit.py` (main count), `check_ctid_absent.py`, `cna_mix.py` and `run_audit.sh`.
- `logs/`: srun logs. `run1/` is a failed partial run (a JSON key error after candidates were written); use `run2/`.
- `run2/frozen_test_cves_in_sft_v3a.txt` and `run2/circl_kev_added_post_sft_v3a_exact_hits.txt`: exact-ID checks of SFT Stage 1 v3a.

## How the current test is built

The 118, 117 and 44 test items of t01, t02 and t03 come from one CTID release: `mappings/kev/attack-16.1/kev-07.28.2025`, created 2025-07-28. A CVE is test because its CTID label was first public on that day, not because the CVE is new. Many test CVEs were published years earlier; for example, CVE-2017-12637 was published in 2017. The input is the NVD description with CVSS strings and ATT&CK IDs removed. The answer is the first CTID technique, and the other CTID techniques of the same type go to `valid_techniques`. The technique rule scores the reply against all of them.

The new items the brief asks for are a different population: CVEs published after the cutoff, with labels that an AI drafts and a person verifies. They should be reported as a separate subset of the new benchmark version and not pooled silently with the CTID-labelled items.

## Source table

Label minutes and token figures are estimates (see the sections below). "Subject check" is pending for every row because `audit/subject_inventory/READY` did not exist when these counts finished. A partial pre-check scanned the built SFT Stage 1 files (final and v3a) for candidate CVE IDs; those hits are given in the risks column.

| Source | URL or file | Licence, item text redistributable | Candidates dated 2025-07-01 or later | Survive subject check | Fit with item format and scorer | Label min per item (t01 / t02 / t03) | Tokens per item, two judges | Risks |
|---|---|---|---|---|---|---|---|---|
| CTID Mappings Explorer, releases after kev-07.28.2025 | github.com/center-for-threat-informed-defense/mappings-explorer; local `data/raw/sources/ctid_mappings_explorer/repo` at 69c2e8e | Apache-2.0 labels; CVE Terms of Use text; yes | 0. Upstream HEAD is 69c2e8e, the same as local. `mappings/kev` holds only attack-15.1/kev-02.13.2025 and attack-16.1/kev-07.28.2025. The last commit that touched KEV mappings is dated 2025-08-28; the only later one (2026-01-20) fixed site links. No branch name, release or recent PR (the 15 most recently updated) refers to KEV. | n/a | Fits as is | 0 (source_original) | 0 | None new. |
| CTID kev-07.28.2025 CVEs missing from the frozen splits | same file | as above | 35 CVEs, all dropped by the generator because the NVD description has fewer than 10 words (34 Microsoft, 1 Citrix). 32 of them were already in the 2024-09-10 set, so their labels were public before the cutoff. At least 3 CVEs (CVE-2024-21413, CVE-2024-29059, CVE-2025-21391, not in the older set) have a label first public after the cutoff; the other 32 were not traced per mapping type. | pending | Needs another input text (the CC0 KEV shortDescription), so it is a format change. Not written to candidates.jsonl. | 0 (source_original) | 0 | A handful of items; not worth a format change. |
| CTID attack_to_cve | github.com/center-for-threat-informed-defense/attack_to_cve; local at 191e870 | Apache-2.0; yes | 0. HEAD 191e870 was committed 2024-04-03, and upstream HEAD and master are unchanged. | n/a | n/a | n/a | n/a | It shares 27 CVEs with kev-07.28.2025, but none of the 27 has an exploitation, primary or secondary label there (the rows checked are "Phase 1" rows with only "Uncategorized"), so they cannot serve as a second-analyst agreement check. |
| CISA KEV, NVD published on or after 2025-07-01 | `data/raw/sources/cisa_kev` (catalog 2026.12.04) joined with the NVD feeds | KEV CC0; item text is the NVD description (CVE Terms of Use, redistribution allowed with notice); yes | 334 KEV CVEs in total; 8 are CTID-mapped (kev-07.28.2025, already frozen t01 or t02 test), which leaves 326 new CVEs (324 NVD-eligible). KEV dateAdded of the 326 by quarter: 19 (2025Q3), 37, 51, 53, 92, 74 (2026Q4 to Dec 4). 121 vendors and 76 CNAs; Microsoft 35, Cisco 24. | pending. The CVE-ID pre-check finds 0 of 324 in SFT Stage 1 final or v3a. All 324 are already t04, t05 or t06 test subjects (323 in t04 test), so they are on the test side of every Stage 3 decontamination. | Fits t01 to t03 as is: same prompt, `{"technique": ...}` answer, `valid_techniques` for alternatives, same technique rule. It needs a new gold loader in place of `load_ctid`, a new `meta.source` and label provenance. t03 needs the verified t02 primary in its prompt. | 1.9 / 3.1 / 4.6 | About 7,000 input and 360 to 3,100 output with lean context; about 13,000 input with rich context | Distribution shift from the CTID-labelled test; AI labels compared with CTID analysts (see below); labels for older CVEs often need a vendor advisory, which cannot go in the item. |
| CISA KEV, dateAdded on or after 2025-07-01, published earlier | same | same | 109 KEV CVEs in total; 18 are CTID-mapped (7 in kev-07.28.2025, already frozen t01 or t02 test; 11 only in attack_to_cve, t04 or t05 train or dev), which leaves 91 new CVEs (89 NVD-eligible) | 0. 85 are in t04, t05 or t06 train and 4 in dev; the other 2 are NVD-ineligible. 53 appear by CVE ID in SFT Stage 1 v3a (52 in final). | Same format, but every one is a drop (no train or dev subject moves to test) | n/a | n/a | These are old CVEs the models trained on. They are written to candidates.jsonl with `in_frozen_split: train` or `dev` so the join records the drop. |
| CISA KEV, both dates before the cutoff, not CTID-mapped | same | same | 802 CVEs (not post-cutoff) | 0. 688 are train, 26 dev and 88 NVD-ineligible. | n/a | n/a | n/a | Listed only to show that the old KEV backlog gives nothing. |
| NVD, non-KEV, published on or after 2025-07-01 ("well documented" tiers) | `data/raw/sources/nvd`, feeds fetched 2026-12-04 | CVE Terms of Use; yes | 137,905 published; 132,978 eligible; tier 1: 111,292; tier 2: 16,897; tier 3: 7,713. Only tier 3 is written to candidates.jsonl. | pending. The CVE-ID pre-check finds 0 of the tier 1+ CVEs in SFT Stage 1. All tier 1 to 3 CVEs are already t04 to t06 test subjects. | Format and scorer fit as is, but the population differs: these CVEs are not known exploited, and the CTID KEV method was written for exploited CVEs. Report them as a separate subset. | 1.9 / 3.1 / 4.6 (likely lower for t01, since most are web application bugs mapped to T1190) | as for KEV (tier 3 descriptions average 118 tokens) | Tier 3 is dominated by a few CNAs: VulDB 47%, GitHub 28%, VulnCheck 17%, and the top 10 CNAs hold 97.6%. Many are small PHP or web projects whose answer is T1190. Without a cap per CNA, the subset rewards the majority answer. |
| CIRCL vulnerability-attack-techniques (SFT Stage 1 source) | huggingface.co/datasets/CIRCL/vulnerability-attack-techniques at 319c3e3; local `data/raw/scaleup/cti/circl/train_cleaned.jsonl` | CC-BY-4.0; n/a (source of drops) | 1,086 CVEs. 8 were published on or after the cutoff, all with `ctid_kev` labels; all 8 are in kev-07.28.2025 and already in the frozen t01 test. 18 more are older CVEs added to KEV after the cutoff: 7 are frozen t01 or t02 test CVEs and 11 are t04 or t05 train or dev subjects (CTID-mapped through attack_to_cve). | 0 overlap with any candidate bucket, so CIRCL causes no drops. None of the 8 post-cutoff CVEs is in SFT Stage 1, because `scripts/scaleup_sft1_circl.py` keeps only pre-cutoff, train-split, attack_to_cve-only rows. By exact ID, 9 of the 18 appear in SFT Stage 1 v3a, all among the 11 train or dev subjects; none of the 125 current t01 to t03 test CVEs appears there. | n/a | n/a | n/a | The brief assumes that post-cutoff CIRCL CVEs are training subjects. That holds for the raw file but not for the built SFT sets. Separately, CIRCL publishes the CTID labels of 111 of the 118 t01 test CVEs (110 of 117 for t02, 43 of 44 for t03), so the current test gold is public in a second place besides Mappings Explorer. |

## Counting method

All Python ran through srun on `prod` (account $SLURM_ACCOUNT, 1 or 2 CPUs, 16 to 48 GB). The job used the repo `src` at 7541b40 and `$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python`. Run commands are in `scripts/run_audit.sh` and the logs are in `logs/`. The random sample for lengths used seed 42.

- Frozen membership is read from the raw frozen files `tNN_{test,train,dev}.jsonl` for t01 to t06, which are supersets of the `.clean` files, keyed by `meta.source_id`. The generator gives each CVE one split across t01 to t06, and no CVE has conflicting splits. `in_frozen_split` in candidates.jsonl is that CVE-level split, with the per-task membership in `notes` (for example `frozen=t04_test,t05_test`). For post-cutoff CVEs, "test" means the CVE is already a t04 to t06 test subject. That is the expected state and is not a drop. A t01 to t03 item for the same CVE would sit in the same split.
- NVD eligibility uses the generator's own `parse_nvd_cve`: rejected, disputed and reserved CVEs are dropped, and a cleaned description needs at least 10 words. Every yearly feed is scanned and filtered on `published`, because CVE IDs from older years are published after the cutoff (CVE-2021-27137 was published 2026-07-16).
- KEV buckets are disjoint: CTID-mapped, published on or after the cutoff, dateAdded on or after the cutoff but published earlier, and both dates earlier.
- "Well documented" rule (non-KEV NVD; counted on eligible records):
  - Tier 1: cleaned description of at least 20 words, at least one CWE ID from any source (NVD, CNA or ADP), and a CVSS v3.1 or v4.0 base vector from any source.
  - Tier 2: tier 1, plus at least 40 words, at least 3 references, and at least one reference tagged Vendor Advisory, Third Party Advisory, Patch, Mitigation or US Government Resource.
  - Tier 3: tier 2, plus at least one reference tagged Exploit or Technical Description.

  Reference tags exist only after NVD analysis. Tiers 2 and 3 are therefore almost all `Analyzed` or `Modified` records (tier 3: 6,672 Analyzed, 1,030 Modified, 11 Undergoing Analysis). In tier 1, 45,805 records are `Deferred`, and 92,612 of 94,395 CWE sets come from the CNA or an ADP only. Word thresholds alone, over all 132,978 eligible records: 20 words 122,733; 40 words 91,216; 60 words 56,802; 100 words 21,737. The tier of each KEV candidate is in its `notes`; of the 324 eligible KEV CVEs published after the cutoff, 49 are tier 3, 88 tier 2, 145 tier 1 and 42 tier 0.
- Expected yield per task uses CTID base rates from kev-07.28.2025 (419 CVEs): 405 (96.7%) have an exploitation technique and 359 (85.7%) a primary impact. Of the CVEs with a primary impact, 158 (44.0%) keep a secondary impact after the generator removes secondaries that equal a primary or its parent. That is 37.7% of all CVEs. For the 324 KEV CVEs this gives about 313 t01, 278 t02 and 122 t03 items before human rejections.
- Leak check on cleaned candidate descriptions, after `strip_technique_ids` as the generator applies it:
  - KEV, post-cutoff: 0 of 324 mention ATT&CK and 0 keep a technique ID. 13 contain the name of an active ATT&CK technique of two or more words. Most matches are incidental ("IP addresses", "multi-factor authentication"); "malicious file" (2), "supply chain compromise" (2), "web shell" (1) and "malicious image" (1) point at a gold-like answer.
  - Frozen t01 test, for comparison: 6 of 118.
  - NVD tier 3: 255 of 7,713, mostly "remote desktop protocol" and "email addresses".

  Text that names the technique is not a real risk here.
- Partial subject pre-check: every line of `outputs/scaleup/sft_stage1_final/sft_stage1.jsonl` and `outputs/scaleup/sft_stage1_v3a/sft_stage1.jsonl` was scanned for CVE IDs. The full check (mid-training v1 and v2, the web seeds, SFT v2, RLVR v2) is the orchestrator's join.

## Label effort and judge agreement

The CTID method assigns all three mapping types for one CVE in one pass, so a reviewer should verify a CVE's t01, t02 and t03 drafts together. These minutes are assumptions; Phase 1 has no measured review times.

| Task | Quick accept (ai_agree) | Full review (ai_disagree) | Assumed ai_agree share | Expected min per item |
|---|---|---|---|---|
| t01 | 1.0 | 4 | 70% | 1.9 |
| t02 | 1.5 | 5 | 55% | 3.1 |
| t03 | 2.0 | 6 | 35% | 4.6 |

Per KEV CVE, weighting by yield (0.967, 0.857 and 0.377 items), this comes to about 6.2 minutes. The 324 post-cutoff KEV CVEs then need about 33 reviewer hours, plus the 30-item blind anchor sample per task at full-review time. A full review often means opening the vendor advisory, because NVD text for older or terse CVEs does not say how the bug is reached.

What the agreement shares rest on, all measured on CTID data:

- **t01 has low label entropy.** It uses 38 distinct first techniques. T1190 is 37.5% of first labels and the top 3 make up 54%, and only 12% of CVEs list an alternative. Two judges will usually agree, but defensible splits among T1190, T1133, T1078, T1203 and T1204.002 are common. Expected exact disagreement is about 25 to 35%.
- **t02 is broader.** It uses 72 distinct first techniques; T1059 is 39% and the top 3 make up 52%. Parent versus sub-technique choices (T1059 or T1059.004) add splits that the scorer half-credits. Expected disagreement is 40 to 50%.
- **t03 is the hardest.** It uses 67 distinct first techniques and the top 1 is only 8.8%. CVEs carry 1.98 secondary techniques on average (up to 12), and 36% list alternatives. CTID gives a secondary for only 44% of CVEs, so whether to give one at all is a judgment call. Expected disagreement is 60 to 70%.
- **Upper bound.** Between the 2024-09-10 and 2025-07-28 releases, CTID kept the same first technique for 96.5% (exploitation), 97.9% (primary) and 86.2% (secondary) of the CVEs labelled in both releases (284, 239 and 116 of the 296 shared CVEs). This is the same team revising its own labels, so it bounds agreement from above.
- **Not independent.** CIRCL agrees with the Stage 3 train gold on 100% of overlapping items (SFT report), but it carries the same CTID labels. attack_to_cve gives no comparable overlap (see the table).

Recommendation for the pilot: run the AI draft blind on a sample of the 118 CTID-labelled t01 test CVEs and measure agreement with CTID's analysts. That is free gold. The judges may have memorised these public labels, so this agreement is an upper bound.

## Tokens per judge call

These estimates use characters divided by 4; the venv has no tokenizer (no transformers or tiktoken).

- **Item text.** The KEV candidate descriptions (sample of 300) average 404 characters, about 101 tokens: p50 307, p90 781, max 2,110. NVD tier 3 descriptions average 471 characters, about 118 tokens. The full item prompt in the t01 format averages 976 characters, about 244 tokens.
- **Methodology.** The local Mappings Explorer checkout holds only mappings and a README, and the KEV JSON leaves the mapping-type descriptions empty, so the only local method text is `methodology.md` of attack_to_cve (the CTID CVE methodology that the KEV mappings follow). It is 26,620 characters, about 6,700 tokens. A condensed summary is assumed at about 1,700 tokens.
- **Technique list.** All 706 active ATT&CK 20.1 techniques as ID and name take 21,113 characters, about 5,300 tokens. The 175 techniques CTID has used, with their first description sentence, take 28,406 characters, about 7,100 tokens.
- **Lean call.** One call per CVE covering all three types needs about 7,700 input tokens: summary, full ID and name list, item, and about 400 tokens of instructions and schema. The rich variant (full methodology plus the described CTID technique list) needs about 14,400.
- **Output.** About 400 tokens for JSON with up to three techniques per type and quoted evidence. Reasoning models are assumed to add 1,500 to 3,000 tokens.
- **Per item, two judges.** A CVE yields about 2.2 items, so per item that is about 7,000 input tokens (lean) or 13,000 (rich) and 360 to 3,100 output tokens. About 96% of the input is a static prefix that can be cached.

## Risks

- **ATT&CK version drift.** The 155 distinct raw IDs in kev-07.28.2025 (ATT&CK 16.1) are all active in 17.1 and 18.0. In 20.1, 3 are revoked and remapped by the resolver. The resolved gold set includes T1685 and T1685.005, which are not in 17.1, and the frozen t03 test already has 3 items with T1685 gold. The scorer does no revoked-ID remapping, so a model that answers the pre-v19 ID earns at most tactic credit. For new drafts, judges should answer in 20.1 IDs, and every judge ID should pass through the resolver before agreement routing. Each item should also record whether its gold has a 17.1 equivalent, so the vocabulary choice is visible.
- **Deprecated and revoked techniques.** No raw 16.1 ID is deprecated in 20.1. Judges trained on older ATT&CK will emit revoked IDs, and the resolver handles them.
- **AI labels compared with CTID analysts.** New gold comes from a different labelling process than the 118 current items, so scores on the two subsets are not directly comparable. The blind run on CTID-labelled CVEs proposed above measures the gap. The dataset card should report the subsets separately.
- **Evidence outside the item.** The item carries only NVD text (CVE Terms of Use). The KEV shortDescription is CC0 and could be added. Vendor advisories and exploit write-ups cannot be redistributed, so a label grounded only in them is not inferable from the item. Such items should be marked or dropped, and the "grounded in the source text" condition for ai_agree should require a span from the NVD or KEV text.
- **CVE text that names the technique.** This is negligible (see the leak check).
- **Licences.** The CVE Terms of Use allow redistribution with the notice. NVD is US government work and KEV is CC0. CTID labels are Apache-2.0, though there are none new.
- **Population shift.** Post-cutoff CVEs come from newer products, and non-KEV NVD CVEs are mostly not exploited, have unanalysed CWE and CVSS, and are dominated by a few CNAs.
- **Small t03 yield.** The CTID base rate gives about 122 t03 candidates from KEV, so t03 will be close to the 100-item floor after rejections.

## Recommendation

Go for t01 and t02 on the 324 post-cutoff KEV CVEs. Treat t03 as conditional: go only if the pilot's t03 disagreement is under about 60%, and otherwise report t03 inside the t01 to t03 family.

Realistic ceilings, assuming 5 to 10% human rejection and few subject-check drops (the SFT pre-check found none):

| Task | Ceiling | Note |
|---|---|---|
| t01 | 280 to 300 | Close to the 300 target but not over it. |
| t02 | 250 to 265 | |
| t03 | 110 to 115 | Just above the 100-item floor. |

KEV adds about 25 to 30 post-cutoff CVEs a month (92 in 2026Q3), so a later refresh adds about 80 per quarter.

To pass 300 per task, add NVD tier 3 non-KEV CVEs as a second, separately reported subset, with a cap per CNA (for example at most 10% per CNA). There are 7,713 of them, so supply is not the limit: reviewer time is, at about 6 minutes per CVE. Do not spend effort on the CTID or attack_to_cve sources, the old-CVE KEV groups or CIRCL: they give no usable new items.
