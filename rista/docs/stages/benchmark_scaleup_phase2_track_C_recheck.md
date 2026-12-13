# Benchmark scale-up Phase 2: re-check of CAPEC example→Pattern (t16) and CAPEC→CWE (t17)

Date: Dec 10 2026. No paid calls and no frozen file changed. Cutoff 2025-07-01. This follows `benchmark_scaleup_audit_track_C.md`.

## Answer

**Not feasible. Neither task can reach 100 test items.**

| Task | Test items now | Realistic new items | Label source | Review hours (estimate) |
|---|---|---|---|---|
| CAPEC example→Pattern (t16) | 39 over 29 patterns | about 10 to 20, only with a judge-and-human route | three judges, then a person | 1 to 5 |
| CAPEC→CWE (t17) | 31 over 21 patterns | 0 | none that is independent of CVE→CWE (t04) | none |

The recommendation stays no growth: report both inside the CAPEC family score. If the user still wants more CAPEC example→Pattern items, they would be a separately reported "CVE description" slice of at most a few dozen.

## 1. Releases after the cutoff

**CAPEC: none.** The latest release is still 3.9 (2023-01-24). There are no new patterns and no new example instances.

**CWE: four rounds of releases, no new CAPEC material.**

| Release | Date | New entries |
|---|---|---|
| 4.18 | 2025-09-09 | 1 weakness, 1 category, 1 view |
| 4.19 (and 4.19.1, no new entries) | 2025-12-11 | 10 categories, 2 views |
| 4.20 | 2026-04-30 | 2 categories, 1 view |
| 5.0 (4.21 in parallel, no new entries) | 2026-10-28 | 15 weaknesses, 9 groupings (the new name for categories), 3 views |

- None of the 16 new weaknesses links to any attack pattern.
- CWE 5.0 (our pin) holds 38 observed examples that cite a post-cutoff CVE. 2 are on a weakness linked to a held-out pattern, and 1 of them points to a single pattern (CVE-2026-7320, CAPEC-540).

Pages, fetched Dec 10 2026 (URLs and hashes in `fetched_20261210/urls.log`):

- https://capec.mitre.org/data/archive.html, https://capec.mitre.org/data/downloads.html, https://capec.mitre.org/news/index.html
- https://cwe.mitre.org/data/archive.html, https://cwe.mitre.org/news/archives/news2025.html, https://cwe.mitre.org/news/archives/news2026.html
- https://cwe.mitre.org/data/reports/diff_reports/ (`v4.17_v4.18` through `v4.20_v5.0`)

## 2. Items written from post-cutoff CVE descriptions

**Prompt and scorer.** A CVE description can be placed in the CAPEC example→Pattern prompt and scored by the unchanged `capec` scorer. It is a different input, though: the prompt asks for the pattern an "attack example" describes, and a CVE description mostly describes a weakness.

**Held-out design.** Test answers must stay among the 58 held-out patterns (46 have a usable CWE). Allowing any pattern would give thousands of candidates but would be a different task.

**Gold from the source relation** (NVD CWE, then the CAPEC related-weakness links). The link says a pattern can exploit a weakness, not that it is the pattern in this CVE, and it is many to many. Counts over the gated Track A lists (319 KEV and 7,713 tier 3 CVEs):

| Tier | CVEs | Held-out patterns reached |
|---|---:|---:|
| Links reach at least one held-out pattern | 4,573 | 40 |
| At most 4 linked patterns, at least one held out | 224 | 18 |
| Links reach held-out patterns only | 104 (101 tier 3, 3 KEV) | 4 |

4,349 of the 4,573 link to 5 or more patterns, so the relation alone cannot name one answer. Only the last tier gives a mechanical gold, and it is badly concentrated:

- Of the 104, 100 pass both gates, and 90 of the 100 have the same answer, CAPEC-540 (Overread Buffers). 74 of those 90 texts say "out-of-bounds" or "over-read".
- The four patterns are CAPEC-540, 47, 38 and 212. CAPEC-47 and 38 already have 2 test items each.
- At 2 new items per pattern, close to the 1 or 2 of the frozen design, this tier gives **7 items**, and the covered patterns go from 29 to 31.

**Gold drafted by three judges and verified.** Upper bounds at 2 new items per pattern, if every reached pattern had two CVEs that truly fit:

| Candidate pool | Patterns | Upper bound |
|---|---:|---:|
| Track A lists, at most 4 linked patterns | 18 | 31 items |
| All post-cutoff NVD, at most 4 linked patterns | 23 | 45 items |
| Track A lists, any number of links | 40 | 80 items |

I read up to 2 candidates for each of the 18 patterns in the first row (31 pattern and CVE pairs). This is my own reading, not a human review, and only of the first 260 characters of each description. 10 pairs fit, in 6 patterns: CAPEC-38, 139, 220, 240, 540 and 620. They are 9 CVEs, because one CVE fits both 220 and 620 and could give only one item. The others do not describe the pattern. For example, both CAPEC-47 (parameter expansion) candidates are other memory bugs, and both CAPEC-273 (response smuggling) candidates are about something else, one of them request smuggling. That is the basis for the estimate of 10 to 20 items, which would put the task near 50 to 60.

**CAPEC→CWE (t17).** All 104 candidates are already CVE→CWE (t04) test items. A CWE gold for a CVE text is the CVE's own CWE, which is the CVE→CWE question again. Taking the pattern's CWE set instead is circular (CVE's CWE, to a pattern, back to its CWEs): for 78 of the 102 single-pattern candidates it equals the CVE's CWE list, and where it differs it can add weaknesses the CVE does not have. No independent item.

**Not counted:** advisories and incident reports used as attack examples. They carry no CAPEC relation, so every label would come from judges.

## 3. Subject gate

| Candidates | Rows | Result |
|---|---:|---|
| The 104 CVE IDs (subject gate) | 104 | 104 pass |
| Draft items for them (full gate, strict) | 104 | 100 pass, 4 fail on text overlap |
| The 58 held-out patterns, ID and name (subject gate) | 58 | 0 pass |

The 224 and 4,573 candidate tiers are subsets of the Track A lists, which passed the subject gate in Track A (319 of 319 KEV and 7,713 of 7,713 tier 3 CVEs). The all-post-cutoff NVD pool (the 45-item bound) was not gated.

The CVE as a subject is new. The answer pattern is not: every held-out pattern ID or name is in the training index, as in Phase 1. So whether any of these items counts as "subject not in training" depends on treating the CVE, not the pattern, as the subject.

The draft items were made only to run the gate. They are not usable items: 2 still contain a CWE ID (CVE→CWE removes those) and nobody has checked their labels.

## Risks if a slice is built anyway

- One easy answer dominates unless the count per pattern is capped.
- Label noise from the many-to-many relation.
- The same CVE texts sit in the CVE→CWE (t04) and CVSS v3.1 (t05) test files (104 of 104), and 48 in CVSS v4.0 (t06), so scores across those tasks are not independent.
- Vulnerability descriptions mixed with attack examples would blur one score, so the slice should be reported apart.
- CAPEC example→Pattern is at the floor in the existing runs (mean 0.000 to 0.017), so a few more items would not separate models.

## Files

Under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/track_E/track_C_recheck/`:

- `fetched_20261210/` (release pages), `scripts/` (`recheck.py`, `recheck2.py`, `gate.sh`, `detail.py`)
- `run1/` (counts, draft items, gate inputs), `run2/` (releases, per-pattern bounds, the sample read above)
- `gate_subject_cve/`, `gate_subject_patterns/`, `gate_full_draft/`
