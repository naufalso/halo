# Benchmark scale-up Phase 2, source-derived labels for the CVE tasks (Part 1)

Dec 11 2026. Branch `naufalso/bsu2-srcgt-cve`. Coordinator task task_c20a5105db7c, worker task task_ea3f718b6c1e.

Tasks: CVE→Technique (t01), CVE→Primary impact (t02), CVE→Secondary impact (t03).

## Outcome

- **a) New CTID labels: none usable.** No CTID release after kev-07.28.2025 has CVE to ATT&CK labels. Only 3 CTID-labelled CVEs have a label first public after the cutoff and are in no frozen split, against the 30 per task needed. Nothing was downloaded and no build was made.
- **b) Rule-based labeller: fails.** On the 68 held-out CTID CVEs, the frozen rules (ctid-rules-1.0.0) put the CVE→Technique label in the CTID set for 18 of 68 (26.5%). It is the CTID first technique for 17 of 68 (25.0%). The bar was 70%. This is below the judges: the majority had 26 of 68 (38%) and the best single judge 30 of 68 (44%).
- **c) Recommendation:**
  - Keep the frozen CVE items (118, 117 and 44) as the only CTID-labelled CVE items.
  - Report any AI-labelled CVE items, the subset `new_kev_ai_human_verified`, as a separate experimental subset.
  - The rules label no build. Nothing is proposed for the 120 KEV CVEs.

## a) New expert labels

Upstream state, read on Dec 11 with `git ls-remote` and the GitHub API (no download):

| Source | Version | Date | CVE labels |
|---|---|---|---|
| CTID Mappings Explorer `main` | 69c2e8e, the same as the local copy | HEAD Nov 18 2026; last commit touching `mappings/kev` Aug 28 2025; a link fix Jan 20 2026 | `kev-02.13.2025` (ATT&CK 15.1, created 2024-09-10): 296 CVEs (284 exploitation, 239 primary, 116 secondary). `kev-07.28.2025` (ATT&CK 16.1, created 2025-07-28): 419 CVEs (405 exploitation, 359 primary, 160 secondary). |
| Mappings Explorer branches and open PRs | `main`, `stp-integration`, `release-please`, `add-parse-stp-mappings`, `Nuxt-Rebuild`, `tid_for_financial_sector` | PRs updated up to Nov 18 2026 | No KEV set besides the two above. The latest PRs are CIS, AWS, GCP, NIST and VERIS mappings. Releases: v1.1.0 (Apr 2024) is the newest. |
| CTID attack_to_cve | 191e870 (tag v1.0.0), the same as the local copy | Apr 3 2024 | 369 CVEs not in Mappings Explorer, all older. |
| Other CTID repositories pushed in 2026 (top-attack-techniques, sightings_ecosystem, mappings-editor, technique-inference-engine, attack-sync) | HEAD | up to Dec 10 2026 | No file whose path names KEV, CVE or vulnerabilities. |

CTID CVEs with a label that are in no frozen split, from `sources_r2/sources/ctid_not_in_frozen.json`:

| Task | CVEs | NVD description under 10 words | Test CVE whose label was public before the cutoff | Other | Label first public on or after the cutoff |
|---|---:|---:|---:|---:|---:|
| CVE→Technique (t01) | 38 | 33 | 5 | 0 | 3 |
| CVE→Primary impact (t02) | 34 | 31 | 3 | 0 | 3 |
| CVE→Secondary impact (t03) | 26 | 12 | 0 | 14 with no primary impact (12 attack_to_cve, 2 Mappings Explorer) | 0 |

- The 3 CVEs with a post-cutoff label are CVE-2024-21413, CVE-2024-29059 and CVE-2025-21391. This is the same set as the Phase 1 audit.
- All three have NVD descriptions under 10 words, so an item would need the KEV short description as input text, which is a format change.
- Three items per task is far below the 30 the brief asks for, so no download, gate run or build was made.

## b) Rule-based labeller

### Method

- **Rules:** `src/cybercti/data/ctid_rules.py`, version `ctid-rules-1.0.0`.
  - Deterministic rules over NVD fields: CWE IDs, the CVSS base metrics AV, PR and UI, and the English description.
  - Each rule carries a tag and a note (`RULE_NOTES`):
    - `method`: the CTID methodology as written, `attack_to_cve/methodology.md`, with its vulnerability type, functionality and exploit technique tables.
    - `kev_train`: a KEV-set convention read off frozen train rows.
    - `fallback`: no other rule fired.
  - Every type always gets an answer, so there are no abstentions. A secondary impact can be "none".
- **Field extraction:** CVSS uses version 3.1 first, then 3.0, 4.0 and 2.0; within a version, the NVD analyst first, then the CNA, then an ADP. CWE IDs come in the order NVD, CNA, ADP, with the NVD-CWE placeholders dropped. NVD feeds are the Dec 4 fetch, with each sha256 checked against its `.meta` file.
- **Calibration data:** frozen TRAIN rows only (`data/processed/stage3/2025-07-01/tasks/t0{1,2,3}_train.jsonl`), 595 CVEs.
  - The 40 Mappings Explorer train CVEs with the latest KEV dateAdded (2023-10-23 or later) were set aside as a check slice before any description was read.
  - The rules were written on the other 555 CVEs, the fit part. It has 194 Mappings Explorer and 194 attack_to_cve CVE→Technique rows.
  - Every t01 to t03 test CVE (the 68 held-out and the 50 tuning CVEs of Track A included) was excluded, and the zero overlap was asserted in code.
- **Iterations:** two fit runs. After the first, two rules changed:
  - the remote service rule was narrowed to RDP, since VPN products were T1190 in the KEV rows;
  - the method's "hard-coded credentials: T1078" exploitation rule was dropped, with 0 hits in 5 firings.

  The check slice and the 27 dev CVEs were scored once, in the second run, on the final rules. No rule changed afterwards.
- **Freeze:** written before the held-out run, in `freeze/freeze_ctid-rules-1.0.0.json`:
  - commit e5235c0;
  - rules sha256 `0dc901fc952563652664135440452444ebb06db82263febff82942aa7b276190`;
  - the NVD feed hashes and the held-out file hash;
  - the bar: 70% on CVE→Technique, applied to the in-set share, the metric of the judges' 44% and 38%.

  The score command checks the hash and refuses a second run.
- **Metric:** `ctid_judge_eval.voter_calibration`, unchanged, the code of Track A's per-judge calibration.
  - CVE→Technique (t01) and CVE→Primary impact (t02) use the first technique of the type. CVE→Secondary impact (t03) uses the first secondary technique left after the rules' own primary list.
  - "In set" means the label is the CTID first technique or one of its `valid_techniques`. "First" means it equals the CTID first technique. "Parent" means it shares a parent with a CTID technique.
- **Disclosure:** before writing rules I read the Track A report and the v3b prompt conventions (`CONVENTIONS_TEXT`), which were shaped on the 50 tuning CVEs, all of them test CVEs. I did not port them. The rules never emit T1055, and they give local attackers T1078, the train convention, not T1068.

### Held-out result (68 CTID CVEs, one run)

| Task | Rules, in set | Rules, first | Rules, parent | Judge majority (v3b) | Best single judge |
|---|---|---|---|---|---|
| CVE→Technique (t01), 68 | **18 (26.5%)** | 17 (25.0%) | 18 | 26 in set (38.2%), 24 first | 30 in set (44.1%), GLM-5.3 and Nemotron 3 Ultra |
| CVE→Primary impact (t02), 67 | 22 (32.8%) | 22 | 28 (41.8%) | 25 in set, 32 parent | 25 in set (DeepSeek V4 Pro, Nemotron 3 Ultra) |
| CVE→Secondary impact (t03), 20 | 1 (5%) | 1 | 1 | 1 in set | 1 in set (every judge) |

Post hoc constant answers on the same 68, computed in the same run and not part of the bar:

| Constant answer | CVE→Technique, in set of 68 |
|---|---:|
| T1190 | 18 |
| T1068 | 19 |
| T1203 | 10 |

For CVE→Primary impact, the constant T1059 gets 30 of 67 in set. That beats the rules (22) and the judge majority (25).

### Per-rule coverage on the held-out CVEs

| Task | Rule (tag) | Fires | In set |
|---|---|---:|---:|
| CVE→Technique | E12 remote application, T1190 (method) | 47 | 18 |
| | E06 local account, T1078 (kev_train) | 10 | 0 |
| | E01 XSS (method) | 4 | 0 |
| | E04 malicious file, E05 browser content | 2 each | 0 |
| | E10 RDP, E02 CSRF, E99 fallback | 1 each | 0 |
| CVE→Primary impact | P09 code or command execution, T1059 (method) | 24 | 16 |
| | P08 privilege escalation, T1068 (kev_train) | 11 | 0 |
| | P19 read data, T1005 (method) | 9 | 3 |
| | P99 fallback, T1059 | 9 | 3 |
| | 7 other rules | 14 | 0 |
| CVE→Secondary impact | S00 none | 11 | 0 |
| | S12 after code execution, T1005 (kev_train) | 5 | 0 |
| | S03 XSS, T1185 (method) | 2 | 1 |
| | S08 read files | 2 | 0 |

Every CVE→Technique hit comes from the T1190 default, so the rules score exactly the constant T1190.

### Train and check results (same metric)

| Part | CVE→Technique in set | Constant T1190 | CVE→Primary impact in set | Constant T1059 | CVE→Secondary impact in set |
|---|---|---|---|---|---|
| Fit part, Mappings Explorer rows | 122 of 194 (62.9%) | 83 (first label) | 83 of 157 (52.9%) | 61 (first label) | 4 of 74 |
| Fit part, all rows | 238 of 388 (61.3%) | 132 | 209 of 502 (41.6%) | 115 | 37 of 198 |
| Check slice (40 latest KEV train CVEs, unseen) | 20 of 39 (51.3%) | 21 | 5 of 37 (13.5%) | 11 | 2 of 18 |
| Dev (27 CVEs, not calibrated on) | 15 of 22 | 13 | 9 of 25 | 9 | 2 of 15 |

On the check slice the rules were already below the constant answers. They fit the older CTID labels and do not carry to the newer ones.

### Why the rules fail

- **The convention shifted.** The held-out gold comes from CVEs first mapped in kev-07.28.2025. The train rows are CVEs that CTID had mapped by 2024-09-10.
  - In the fit part's Mappings Explorer rows, T1068 is the first exploitation technique for 4 of 194 and T1055 for none. On the held-out set, the constant answer T1068 is in the CTID set for 19 of 68 (measured here).
  - Track A traced the judges' gap to CTID's use of T1068 and T1055 on the newer CVEs (Track A's finding, not measured here).
  - The two train-derived rules for local attackers (E06, T1078; P08, T1068 as primary) fired 21 times on the held-out set and never matched.
  - A labeller calibrated only on train rows cannot learn a convention that is absent from them.
- **The labels are not a function of the NVD fields.** Even on the fit part, the best rules reach about 63% for CVE→Technique on KEV rows, against 43% for the constant T1190.
  - Product-level choices make up most of the remaining errors: Flash Player as T1189 or T1204.002, VPN products as T1133, T1190 or T1556.
  - For CVE→Secondary impact, the KEV labels name what attackers did (ransomware T1486, mining T1496, exfiltration T1041), which the NVD text rarely states.

### The 120 KEV CVEs (no relabelling)

Rules against the AI majority of the subset `new_kev_ai_human_verified`, computed after the freeze:

| Task | Both labelled | Same label | Same parent | Rule label in the AI label set | AI with no majority | AI "none" |
|---|---:|---:|---:|---:|---:|---:|
| CVE→Technique (t01) | 113 | 55 (48.7%) | 55 | 65 | 7 | 3 |
| CVE→Primary impact (t02) | 114 | 59 (51.8%) | 69 | 60 | 6 | 4 |
| CVE→Secondary impact (t03) | 107 | 51 (at least 47 are "none" on both sides) | 4 | 51 | 13 | 92 |

For CVE→Secondary impact, the 13 CVEs with no AI majority include the 10 with no CVE→Primary impact majority. The bar was missed, so nothing is proposed for these CVEs.

## c) Recommendation

1. **Frozen items.** Keep the frozen CVE items as the CTID-labelled core of the three tasks: CVE→Technique 118, CVE→Primary impact 117, and CVE→Secondary impact 44, which is scored inside the CVE→ATT&CK family with its 3 known limits.
2. **AI-labelled items.** Report AI-labelled CVE items (`new_kev_ai_human_verified`, pending human review) only as a separate experimental subset, always with and without it, as the user decided on Dec 10.
3. **No source-derived growth in this version.**
   - A labeller calibrated only on train rows does not replace CTID's analysts: on the newest CTID labels it does no better than a constant answer. This does not show that no rule set could work; the brief kept the test CVEs out of calibration.
   - New source-derived CVE items need a new CTID KEV release. Watching `mappings/kev` in Mappings Explorer is enough; a new set would go through the kit as `label_source: ctid_source`.

## Outputs

Under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/srcgt_cve/` (not in git):

- `sources_r2/sources/`: part a counts and per-CVE rows. `sources/` is an earlier run without the label dates of CVEs that have no NVD record.
- `table/`: the fit part (`fit.jsonl`), the check slice (`check.jsonl`) and dev (`dev.jsonl`), with NVD features and gold; `fit_stats.json` holds the fit-part counts and the NVD feed hashes.
- `fit/fit_r1.json` and `fit/fit_r2.json`: fit runs. Only `fit_r2.json` holds the check slice and dev numbers.
- `freeze/freeze_ctid-rules-1.0.0.json`, `score/heldout68_ctid-rules-1.0.0.json` and `kev/kev120_ctid-rules-1.0.0.json`.
- `code/`: the code snapshots each run used. `e5235c0/` comes from `git archive` and was used for the freeze, the score, the KEV comparison and `sources_r2`; `dirty_*` are the fit iterations.
- `run.sh` (wrapper) and `logs/`.

All Python ran through srun on prod (account $SLURM_ACCOUNT, 2 CPUs, 8 to 32 GB, no GPU), with `$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python` and `PYTHONPATH` set to the snapshot's `src`. There were no API calls and no downloads.

## Code and tests

- `src/cybercti/data/ctid_rules.py`: feature extraction, rules, rule notes, and the judge answer shape.
- `scripts/bsu2_srcgt_cve.py`: the `sources`, `table`, `fit`, `freeze`, `score` and `kev` subcommands.
- `tests/test_ctid_rules.py`: 15 tests on synthetic NVD records, all passing through srun. They cover extraction preferences, rule outputs, the answer shape with the resolver, the metric call and rule notes.

Frozen test files, existing builds, `data/manifests` pins and RISys-Lab/CyberCTI-Benchmarks are unchanged. Nothing was pushed.
