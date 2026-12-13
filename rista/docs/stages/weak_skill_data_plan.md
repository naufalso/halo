# Weak-skill data plan (Dec 11)

Status: plan only. No data was generated, no paid API was called, no GPU was used. All numbers below come from read-only analysis run with srun on prod nodes. The scripts and their full outputs are outside git:

- `$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/weak_skill_plan/w1_bench.py` (per-category scores, ATE and RMS tiers, NER per type, BFCL and MATH failure kinds), output `w1_out.txt`
- `.../weak_skill_plan/w2_train.py` (what the RISTA, Stage 1 and Stage 2 SFT files hold), output `w2_out.txt`
- `.../weak_skill_plan/w3_ner_fmt.py` (AnnoCTR train rows against the AnnoCTR test distribution; BFCL and MATH parse-failure shapes), output `w3_out.txt`
- `.../weak_skill_plan/w4_checks.py` (AnnoCTR per-type counts for three models, RMS and ATE join, CKT and CTIBench MCQ by ATT&CK domain), output `w4_out.txt`
- `.../weak_skill_plan/w5_annoctr_epochs.py` (AnnoCTR empty-gold accuracy and per-type counts after mid-training, one and two Stage 2 epochs, RISTA and base), output `w5_out.txt`

"New" is MT-v2 + SFT-v3 (S2 2 ep), "RISTA" is MT-v1 + SFT-v2, "base" is Gemma 4 26B-A4B. Scores are from the final full-set runs (`outputs/stage5/eval/{su_v3a_ep2_final,final_r9,final_base}`). No test item text is reproduced here; only formats, counts and category labels.

## 0. How the headline weighs each benchmark

CTI-15 item-weighted has 17,791 items, so one headline point is 178 item-points (items times score points / 100). Weights: Athena CKT 16.8%, AnnoCTR 16.5%, CTIBench MCQ 14.1%, Athena RCM 11.2%, Athena VSP 11.2%, APTNER 8.7%, CTIBench RCM 5.6%, CTIBench VSP 5.6%, Athena ATE 2.8%, Athena RMS 2.8%, CyberMetric 2.8%, AZERG 0.6%, Athena TAA 0.6%, CTIBench ATE 0.3%, CTIBench TAA 0.3%. CVE→Technique, KQL→Technique, SPL→Technique and Sigma rule writing are on the frozen CTI test, not in CTI-15: they have zero headline weight and cannot enter the top 3 by this criterion. They are covered in section 8.

Teacher gap times items (DeepSeek-V4.1-Flash minus RISTA on the selection sample, from `outputs/stage5/compare/open_models.md`, times full-set n), the coordinator's ranking metric:

| Benchmark | Teacher | RISTA (sample) | Gap | n | Gap x n (item-points) |
|---|---:|---:|---:|---:|---:|
| CTIBench MCQ | 83.3 | 75.7 | 7.6 | 2500 | 190 |
| Athena CKT | 91.3 | 85.0 | 6.3 | 2996 | 189 |
| Athena RCM | 81.3 | 76.2 | 5.1 | 2000 | 102 |
| Athena ATE | 84.7 | 67.8 | 16.9 | 500 | 85 |
| APTNER | 67.9 | 62.4 | 5.5 | 1539 | 85 |
| Athena VSP | 90.4 | 88.3 | 2.1 | 2000 | 42 |
| CTIBench VSP | 92.8 | 89.9 | 2.9 | 1000 | 29 |
| Athena RMS | 52.1 | 46.7 | 5.4 | 500 | 27 |
| CTIBench RCM | 81.3 | 78.6 | 2.7 | 1000 | 27 |
| CTIBench TAA | 68.8 | 37.2 | 31.6 | 50 | 16 |
| Athena TAA | 35.4 | 23.1 | 12.3 | 100 | 12 |
| CTIBench ATE | 83.7 | 69.7 | 14.0 | 60 | 8 |
| AZERG | 56.0 | 50.4 | 5.6 | 108 | 6 |
| AnnoCTR | 33.4 | 38.6 | -5.2 | 2938 | negative |

Two corrections to this metric, both from the analysis below. AnnoCTR has a negative teacher gap but the largest gold-label gap: the model fails a labelling convention that gold rows can teach and a teacher cannot (section 3). RMS has a small teacher gap, but a plain catalog lookup beats the teacher: listing the ATT&CK 17.1 mitigations of the model's own predicted parent technique would score 55.3 against the model's 43.9 and the teacher's 52.1 (section 5).

## 1. Constraints that shape every recipe

- Licensing (docs/06): only licensed, train_ok sources. Test-only: SigmaHQ (DRL 1.1, this includes the MISP galaxy `sigma-rules.json` cluster), CTIBench and AthenaBench, APTNER (license unspecified, `train_ok: false`), MINERVA data, BFCL. No OpenAI or Meta outputs as training data. Nebius outputs are not for training. Teacher traces come from Baseten DeepSeek (MIT model license).
- Nebius rows: the current Stage 2 file v3c still holds about 4,469 Nebius teacher rows (t12, t13, t14). Any retrain should start from the v4 Stage 2 file (`outputs/scaleup/sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl`, Nebius rows swapped for Baseten rows or dropped), not from v3c.
- `misp_galaxy` is `train_ok: true` only as rewrite seeds, and that is still pending the user (sources.yaml note). Its Tidal clusters are not on the allowed list. Its Malpedia cluster is CC BY-NC-SA and not used.
- No downloads in this task. Two builds below would benefit from one (ATT&CK Mobile and ICS STIX bundles, CISA ICS advisories); each is marked as needing approval, with a fallback that uses only local files.
- Pool partitioning: every CTI item belongs to exactly one of RL, Stage 2 or Stage 1 (Stage 1 report, step `2_exclusions`). The GRPO run uses 100 steps x 32 prompts = 3,200 prompts, so most RL-reserved items never train. For small tasks this is where unused items sit (section 8).
- Baseten budget: the teacher ledger stands at 43.68 USD of the 100 USD credit, and the benchmark judging has its own cap of up to 40 USD on the same credit, so the free remainder may be as small as about 16 USD. The ledger runs about 1.5x list price (it counts rejected speculative tokens). Builds that pass the remaining credit are paid calls and need the user's approval. Costs below are given at list price ($0.60 input, $2.40 output per million tokens, DeepSeek-V4.1-Flash-1017-Fast) and as ledger estimates.
- Measured teacher usage per call (Baseten ledger, Dec 10): t12 134 in / 684 out tokens, t13 120 / 773, t14 120 / 1,726, t20 248 / 801. Rate: 1.5 calls per second configured (90 per minute, the key is shared with the judging client, which used about 60 per minute on Dec 10), so plan on about 4,000 calls per hour.
- Decontamination tooling (all exist):
  - `python -m cybercti.data.dedup --train <jsonl> --against data/processed/benchmarks/*.jsonl data/processed/stage3/2025-07-01/tasks/*_test.jsonl --out-dir <dir> --write-clean` (exact normalized text, word 13-grams after template removal, MinHash 0.8 on 5-gram shingles; `src/cybercti/data/dedup.py`).
  - The t20 and t21 extra checks in `scripts/scaleup_build_t20_t21.py`: NER text equality, shared 13-grams and shared 8 to 12 word sentences with any NER benchmark or MINERVA passage; MCQ stem equality, stem 13-grams, TF-IDF cosine of stem plus gold at 0.5 (0.4 for description questions) against every `mcq` benchmark.
  - `scripts/stage5_overlap.py` for per-eval-item overlap lists, so every result can be reported with overlap removed (as in `outputs/coordinator/cmp/final_actor_style.md`).
  - `scripts/scaleup_check_stage_overlap.py` for zero overlap between RL, Stage 2 and Stage 1, and `scaleup_rl_v3.Rules` for the held-out CVE rule.

## 2. Knowledge MCQ (Athena CKT, CTIBench MCQ)

**What the benchmarks ask.** Both are single-answer multiple choice with a JSON reply `{"choice": "<LETTER>"}`, scored by exact letter. CKT has five options (A to E), CTIBench MCQ four. The item metadata names the source page. CKT (n 2,996): ATT&CK techniques, software, groups, mitigations, data sources, campaigns (Enterprise, Mobile and ICS), CWE and CAPEC catalog pages, and CISA ICS and CSA advisories. CTIBench MCQ (n 2,500): ATT&CK technique pages (Enterprise, Mobile, ICS), CWE and CAPEC pages, and a small set of framework documents (NIST CSF, NIST incident handling, STIX, TAXII, Diamond Model, GDPR).

**Where we lose (new / RISTA / base, domain from the URL's ATT&CK ID checked against the Enterprise bundle):**

| Slice | n | New | RISTA | Base |
|---|---:|---:|---:|---:|
| CTIBench MCQ, Enterprise techniques | 936 | 73.8 | 73.5 | 70.9 |
| CTIBench MCQ, non-Enterprise (Mobile or retired) techniques | 338 | 65.7 | 64.2 | 67.2 |
| CTIBench MCQ, ICS techniques | 304 | 70.7 | 75.3 | 73.7 |
| CTIBench MCQ, CWE pages | 543 | 77.9 | 73.7 | 72.7 |
| CTIBench MCQ, CAPEC pages | 217 | 86.6 | 87.6 | 83.9 |
| CKT, Enterprise techniques | 799 | 85.5 | 87.2 | 77.3 |
| CKT, Enterprise software | 558 | 88.4 | 89.4 | 84.8 |
| CKT, CISA ICS advisories | 338 | 77.2 | 79.3 | 79.9 |
| CKT, non-Enterprise techniques | 120 | 72.5 | 69.2 | 74.2 |
| CKT, ICS techniques and mitigations (T0xxx, M08xx and M09xx; 108 items) plus 57 software pages whose ID is not in the Enterprise bundle | 165 | 82.4 | 86.7 | 86.1 |
| CKT, CWE pages | 377 | 84.9 | 83.8 | 82.0 |

**What our SFT data has.** Stage 1: 13,622 catalog rows (ATT&CK Enterprise 17.1 technique, tactic, software, group alias and mitigation lookups; CWE and CAPEC id and description) and 10,310 t21 MCQ rows; Stage 2: 11,975 t21 rows with Gemma reasoning, no catalog rows. t21 is template MCQ from Enterprise 17.1, CWE and CAPEC only (four options; kinds such as technique-from-description, mitigation-technique, technique-data-component, tactic-technique, capec-from-description). It uses no group descriptions and no `uses` relationships, to protect the Attribution and Procedure tests. RISTA had none of this (1,689 catalog_mitigations rows only). Result: CWE questions gained (+4.2 over RISTA on CTIBench), technique questions did not move, and CKT fell 1.0. So more template questions of the same kinds is a weak bet. The gaps are (a) Mobile and ICS ATT&CK, absent from our data (Enterprise-only bundles on disk), with the model at or below base there; (b) technique page content that template questions do not cover (technique-specific mitigation text on `mitigates` relationships, detection text, platforms, sub-technique distinctions); (c) CISA ICS advisories, where the trained models are below base.

**Licensed, non-test sources.**

| Source | License | Unique items | Local? | Contamination risk |
|---|---|---|---|---|
| ATT&CK Enterprise 17.1 STIX (`data/raw/catalogs/attack/`) | MITRE ATT&CK ToU | 679 techniques and sub-techniques active before the cutoff, 44 mitigations, 755 software, data components | yes | Medium: both benchmarks were LLM-written from the same pages; overlap is knowledge, not text, but near-paraphrased stems are possible. Run the t21 MCQ checks. |
| ATT&CK Mobile and ICS STIX (attack-stix-data) | MITRE ATT&CK ToU | Mobile and ICS techniques, software, assets and mitigations (counts to be read after download) | no, download of a few tens of MB needs approval | Same as above |
| MISP galaxy copies of Mobile and ICS ATT&CK (`data/raw/scaleup/open_cti/misp-galaxy/clusters/mitre-ics-techniques.json` 79, `mitre-mobile-attack-attack-pattern.json` 77) | wrapper CC0-1.0 or BSD-2; content MITRE ToU | about 156 | yes | Same; older ATT&CK versions; `train_ok` pending the user |
| CWE (`cwec_latest.xml`) | MITRE CWE ToU | 943 live weaknesses | yes | Medium, same reason |
| CAPEC (`capec_latest.xml`) | MITRE CAPEC ToU | 469 train-split patterns (t16/t17 test patterns excluded) | yes | Medium |
| CISA ICS advisories (CSAF, cisagov) | US government work | thousands | no, download needs approval | High unless the advisories named in CKT item URLs are excluded by ID |

**Build recipe (teacher-written questions plus teacher-answered traces).** Per source page (Enterprise technique with its `mitigates` relationship texts and detection text, software, mitigation, data component; CWE; train-split CAPEC; Mobile and ICS if approved): DeepSeek Flash with thinking off writes 4 questions with 4 or 5 options and a key, grounded only in the page text, with distractors from the same family. Then DeepSeek Flash with thinking on answers each question without the page; keep a trace only when its letter equals the key (self-consistency filter), so each kept row is a Stage 2 row with reasoning. Never use group descriptions or `uses` relationships (t15 and t12 to t14 test). Run the t21 MCQ checks and the dedup module against every benchmark and CTI test file; report MCQ results with overlap removed.

Row targets: 1,500 pages x 4 = 6,000 questions, about 5,000 kept rows (Enterprise 3,500, CWE and CAPEC 1,000, Mobile and ICS 500 if approved). Cost: generation 1,500 calls x (1,200 in + 1,500 out) = 6.5 USD list; answers 6,000 x (300 in + 900 out) = 14.0 USD list; about 20.5 USD list, 31 USD ledger. Wall time: 7,500 calls, about 2 hours of API time; build and decontam about 1 hour.

Expected effect: the teacher gap is 379 item-points over the two benchmarks. If distillation closes 20 to 40% of it, that is 75 to 150 item-points, +0.4 to +0.85 headline. Confidence is moderate at best, given that 20.7k template MCQ prompts did not move technique questions.

## 3. CTI NER (AnnoCTR, APTNER, AZERG)

**What the benchmarks ask.** One sentence (AnnoCTR, APTNER) or a short passage (AZERG), a fixed entity type list in the prompt, reply `{"entities": [{"text", "type"}]}`. Score is exact span-and-type set F1 per item; an empty gold with an empty reply scores 1.0 and any entity on an empty gold scores 0. AnnoCTR text is the tokens joined by spaces, built exactly as our t20 AnnoCTR rows are.

**AnnoCTR (n 2,938, new 42.8, RISTA 43.1, base 40.2).** 1,334 items (45.4%) have empty gold. The new model puts entities on 716 of them (score 0 each); RISTA on 682, base on 769. Mean score on non-empty items: new 40.7, RISTA 40.4, base 38.7. Per type (new): CON has 0 true positives against 423 gold and 309 false positives; TECHNIQUE 35 TP, 540 FP, 317 FN; CLICommand/CodeSnippet 19 TP, 430 FP; TOOL 24 TP, 309 FP. The false positives on empty-gold items are mostly CLICommand/CodeSnippet (268), CON (198), ORG (112) and TECHNIQUE (107). The 716 replies with entities on empty-gold items alone are 4.0 headline points.

The training stages move this directly (empty-gold accuracy / mean score on non-empty items, `w5_out.txt`): mid-training only (MT-v2) 58.6 / 39.9, which is 48.4 overall; after SFT Stage 1 and one Stage 2 epoch 45.1 / 43.2; after the second Stage 2 epoch 45.3 / 40.7; RISTA 46.3 / 40.4; base 42.0 / 38.7. So the SFT stages, whose AnnoCTR rows are 5.6% (Stage 1) and 28.8% (Stage 2) empty, cut empty-gold accuracy by 13 points, gained 3 points on non-empty items after one epoch and gave most of that back in the second. This is consistent with the empty share of the rows driving abstention, but it is a correlation across stages, not a controlled test.

Scorer note, reported as required: a reply that is always empty would score 45.4 on AnnoCTR, above every model. Training must not chase that; the guardrail below tracks non-empty F1 separately.

**What our SFT data has.** Stage 1: 2,685 AnnoCTR rows (thinking off), only 5.6% with empty gold, 1.68 entities per row. Stage 2: 1,449 AnnoCTR rows with reasoning, 28.8% empty, but with almost no CON (10) or TECHNIQUE (15) entities, because Stage 2 keeps a self-sampled trace only when its F1 is exactly 1.0 (`t20_min_f1: 1.0` in `configs/scaleup_sft_stage2.yaml`), which selects the easy types. The raw AnnoCTR train split has 7,570 sentences from 70 reports, 3,857 (51%) with no entity; dev has 1,550 sentences from 16 reports. The t20 generator caps empty sentences at 25% (`EMPTY_SHARE_MAX`) and the Stage 1 assembly cut them further. RISTA had no NER rows at all and scores the same, so the existing 4,134 AnnoCTR rows (568 empty) taught nothing measurable on balance. The prompt template of the t20 AnnoCTR rows is identical to the benchmark's (system and user text compared), so the format is not the cause. The dev eval has no AnnoCTR-schema items (its 300 t20 items are all CyNER schema), so no dev signal exists yet. The teacher scores 33.4, below RISTA, so teacher traces are the wrong route here; the convention lives only in the gold labels.

**APTNER (n 1,539, new 63.1).** TOOL is the weak type: 828 gold, recall 0.19 (APTNER labels generic tools and channels as TOOL). IDTY recall 0.05, ACT 0.21, VULNAME 0.18. No APTNER training data is licensed. **AZERG (n 108, new 52.7)**: INFRASTRUCTURE F1 0.14, ATTACK_PATTERN 0.20, COURSE_OF_ACTION 0.09; small weight.

**Licensed, non-test sources.**

| Source | License | Unique items | Contamination risk |
|---|---|---|---|
| AnnoCTR train (`data/raw/scaleup/cti/annoctr_cc_by_sa/train.json`) | CC-BY-SA-4.0, own file and Hub config | 7,570 sentences, 70 reports | Low: different reports from the test split; the t20 checks drop any shared 13-gram or 8 to 12 word sentence with a benchmark |
| AnnoCTR dev (`.../dev.json`) | CC-BY-SA-4.0 | 1,550 sentences, 16 reports | Low; keep 500 as our own held-out check |
| AZERG train (`data/raw/scaleup/cti/azerg/`, native rows Apache-2.0, AnnoCTRPlus rows CC-BY-SA) | as stated | T1 and T2 train files, consolidated train | Medium: same source family as the AZERG test; t20 checks apply |
| CyNER train (`data/raw/scaleup/cti/cyner/`) | MIT | train split, 71k token lines | Low; schema differs from all three benchmarks |
| CISA advisories with `license_note us_gov` (73) | US government work | 73 documents | Low; input text only, for teacher-labelled APTNER-schema rows |

**Build recipe A, AnnoCTR convention rows (gold labels, no API needed).** Rebuild the AnnoCTR t20 rows from the full train split plus the upstream dev split minus a 500-sentence held-out set, with no empty cap (keep the natural 45 to 51% empty share), one row per sentence, exact eval prompt format. For Stage 2 (thinking on), give each row a short reasoning that walks the type list and states which spans are entities, built by template from the gold (for example, for an empty sentence: no span names a group, malware, tool or technique as defined, so the list is empty). If the remaining Baseten credit allows, an optional variant uses gold-hinted DeepSeek rationales with the existing hint pipeline (`scripts/stage4_teacher_hint.py`, hint judge), checked so the final answer equals the gold exactly. Replace the current Stage 2 AnnoCTR file (1,449 rows) with the new one; keep it in its own CC-BY-SA file and Hub config.

Row targets: about 8,600 rows (about 4,100 empty). Cost: 0 USD for template reasoning; the hinted variant is 8,600 calls x (450 in + 600 out) = 15 USD list, 22 USD ledger, about 2.5 hours. Build and t20 checks: about 1 hour on prod.

Guardrail: on the 500 held-out dev sentences, report empty-gold accuracy and mean F1 on non-empty gold separately, before and after. Accept only if non-empty F1 does not fall by more than 2 points; a model that gains only by abstaining is a regression in our terms.

Pilot before the main retrain: because no controlled test exists, run a 1-epoch Stage 2 pilot (4 H200, about 1 h 20 min) with only the AnnoCTR file swapped, while the Baseten builds run, and score it on the 500 held-out dev sentences and on the public AnnoCTR set. Add the held-out set to the dev eval permanently.

Expected effect: getting back to the mid-training level on empty-gold items (58.6) while keeping the one-epoch non-empty level (43.2) gives 50.2, +7.4 on AnnoCTR, +1.2 headline. Recovering half of the 716 replies with entities on empty-gold items is about +360 item-points (+2.0 headline). Range +3 to +12 on AnnoCTR, +0.5 to +2.0 headline. This is the largest lever in the plan; confidence is moderate, since the existing AnnoCTR rows already failed once and the mechanism is inferred from stage-to-stage correlation.

**Build recipe B, APTNER-schema rows (optional, unverified labels).** DeepSeek Flash with thinking on labels licensed sentences (AnnoCTR train text, us_gov CISA advisories) with the APTNER type list and a written type guide (definitions only). No gold exists, so rows are distillation of a teacher that itself scores 67.9. Row target 3,000; cost 3,000 x (400 in + 900 out) = 7.2 USD list, 11 USD ledger; 1 hour. Expected +0.1 to +0.2 headline; low confidence because the TOOL convention is hard to state without examples. Not in the top 3.

## 4. Root-cause mapping (Athena RCM, CTIBench RCM)

**What they ask.** A CVE description, reply `{"cwe": ["CWE-<num>"]}`, scored by soft F1 with credit for CWE parents and children at distance 1 (0.5) and 2 (0.25), and alternative golds where given.

**What we have.** CVE→CWE grew 61x (131,514 distinct prompts; Stage 2 has 12,091 rows with reasoning). Athena RCM moved +0.4 over RISTA, CTIBench RCM +0.3. The teacher gap is 102 + 27 item-points.

**Sources.** NVD (US government work, CVE ToU), GitHub Advisory Database (CC-BY-4.0), ExploitIntel consensus (CC-BY-4.0, left out of Stage 1 because it repeats t04 gold). All local; contamination by CVE ID is controlled by the held-out CVE rule and the `scaleup_rl_v3.Rules` scan.

**Recipe.** Teacher traces (DeepSeek, thinking on, unhinted) on t04 items where Gemma's own samples failed, kept when the soft F1 is 1.0. Row target 3,000; cost 3,000 x (200 in + 800 out) = 6.1 USD list, 9 USD ledger; 1 hour. Expected +0.1 to +0.3 headline; volume alone has already failed here, so this ranks fourth.

## 5. Mitigation strategies (Athena RMS) and technique extraction (Athena ATE, CTIBench ATE)

**What they ask.** RMS: an attack scenario, reply `{"mitigations": ["Mxxxx"]}`, scored by F1 with half precision credit for mitigations of the parent technique. ATE: the same scenario text, reply `{"technique": "Txxxx"}` at parent level, with credit 1.0 exact, 0.5 same parent, 0.2 same tactic. All 500 RMS scenarios are also the 500 Athena ATE scenarios, each about a different technique (352 sub-techniques). For all 500 RMS items the gold set equals the ATT&CK 17.1 direct mitigations of the gold technique. CTIBench ATE (n 60) gives a software description and accepts any of its techniques.

**Analysis.** New RMS mean 47.7 when its ATE answer has the exact parent, 36.6 otherwise. Mean precision 0.47, recall 0.51, 2.97 mitigations per reply against 2.47 in gold. Looking up the 17.1 mitigations of the model's own predicted parent would score 55.3 (RISTA 55.0), above the model's reply (43.9) and the teacher (52.1). With the gold parent the lookup scores 73.6, with the gold sub-technique 100. So the model does not recall the technique-to-mitigation table well, and sub-technique choice is the next limit. ATE tiers (new): 327 exact, 63 same tactic, 110 none.

**What we have.** Procedure→Mitigations (t14): RISTA 9,022 rows (7,400 prompts); new Stage 1 4,907 rows thinking off and Stage 2 only 1,963 rows (pass-limited; mostly teacher rows, part of them Nebius). Stage 2 has no catalog rows; Stage 1 has 1,719 catalog_mitigations rows thinking off. No scenario-style inputs anywhere (t14 inputs are procedure sentences). Athena RMS fell 3.4 against RISTA.

**Sources.** ATT&CK Enterprise 17.1 (local, MITRE ToU): 679 techniques and sub-techniques, 575 with mitigations, 44 mitigations. t14 train pool 9,619 items (6,028 in Stage 1, 1,870 in Stage 2, 1,524 in RL). Contamination: the label space is the same as the test (500 of the 679 techniques have a test scenario); that is licensed catalog knowledge, but generated scenario text must pass MinHash and 13-gram checks against Athena ATE and RMS, CTIBench ATE and the t12 and t14 test files. The scenario generator must never see benchmark scenarios.

**Recipe.**
1. Table recall rows (gold, template reasoning, no API): for every technique and sub-technique, "Which ATT&CK mitigations address <ID name>?" with the 17.1 direct list, reasoning that names the parent and why each mitigation applies (from the `mitigates` relationship text). Three phrasings each, about 1,700 rows, in Stage 2.
2. Scenario rows: DeepSeek Flash with thinking off writes 2 new scenarios per technique or sub-technique from its ATT&CK description (about 1,350 calls x (400 in + 300 out) = 1.3 USD list). Each scenario gives one RMS-format row (gold = 17.1 direct mitigations of that sub-technique) and one ATE-format row (gold = parent). Traces: gold-hinted DeepSeek with thinking on, final answer must equal the gold (2,700 calls x (300 in + 1,200 out) = 8.3 USD list).
3. Restore t14 volume in Stage 2: hinted traces for 3,000 t14 items without a Stage 2 row, moved from the unused part of the RL reserve or from Stage 1 (3,000 x (150 in + 1,700 out) = 12.5 USD list).

Row targets: 1,700 + 2,700 + 3,000 = 7,400 rows. Cost: about 22 USD list, 33 USD ledger (steps 1 and 2 alone: 9.6 USD list, 14 USD ledger). Wall time: about 7,000 calls, 2 hours; build 1 hour.

Step 3 is not optional when the retrain starts from v4. In v3c, 1,732 of the 1,969 Stage 2 t14 rows (before decontam) were teacher rows and 1,485 of the 4,486 Nebius items were t14; the v4 swap replaced 1,272 t14 rows with Baseten rows and dropped 208, so v4 holds 1,755 t14 rows. decisions.md records the 1-epoch v4 dev run at Procedure→Mitigations 58.8 against 61.3 for line A, and its general mean below the floor. No 2-epoch v4 result exists, so the v4 base itself is untested at the setting we would use.

Expected effect: RMS +5 to +12, Athena ATE +2 to +6, so 35 to 90 item-points, +0.2 to +0.5 headline; it should also lift Procedure→Mitigations on the CTI test. High confidence in direction (the lookup result shows the missing knowledge directly), small headline weight.

## 6. Attribution (Athena TAA, CTIBench TAA)

**What they ask.** A threat report (Athena: an LLM-written profile with technique IDs; CTIBench: a vendor report with the actor masked), reply up to 3 ranked group names, scored 1.0 for the first rank and less for later ranks, alias-aware through ATT&CK groups. Both trained models are below base (Athena 22.6 / 23.4 / 29.6). 70 of 100 Athena items and 44 of 50 CTIBench items have a gold group known to ATT&CK 17.1.

**What we have.** Attribution (t15): 170 distinct prompts in the new data, from masked ATT&CK group descriptions; Actor profile (t18) 35.

**Sources.** ATT&CK groups (MITRE ToU), but group descriptions are the t15 test, so they cannot be used as inputs. MISP threat-actor galaxy (856 actors with aliases, country, refs; CC0 or BSD-2, rewrite seeds only, `train_ok` pending the user). CISA us_gov advisories (73) naming publicly attributed groups. Risk: medium (actor names are labels shared with test; text must pass 13-gram checks against both TAA files and t15 and t18 test).

**Recipe.** DeepSeek writes report-style summaries from structured facts (aliases, targets, malware, techniques from ATT&CK `uses` of groups not in t15 test, country), masked actor, gold group; hinted traces. Row target 1,000; cost about 4 USD list. Expected at most +0.1 headline (150 items). Not in the top 3; the first step is to find why training lowered TAA below base (likely over-hedging), which is a format issue for the dev check, not a data volume issue.

## 7. CyberMetric and VSP

CyberMetric (96.0) and both VSP sets (89.7, 90.3) are at ceiling; no build proposed.

## 8. CTI-test weak tasks (zero CTI-15 weight)

What each task asks:
- CVE→Technique (t01): an NVD CVE description; reply `{"technique": "Txxxx.xxx"}`, the exploitation technique under the CTID CVE-to-ATT&CK method; scored by the `technique` scorer (1.0 exact, 0.5 same parent, 0.2 same tactic).
- KQL→Technique (t07): a Microsoft Sentinel analytic rule (name, description, KQL query, technique names masked); reply `{"technique": ...}`; `technique` scorer.
- SPL→Technique (t08): a Splunk detection (SPL search and prose, masked); reply `{"technique": ...}`; `technique` scorer.
- Sigma rule writing (t19): a behaviour description and a Windows log source; reply `{"rule": "<Sigma YAML>"}`; the `sigma_exec` scorer runs the rule on real Sysmon events: 0.6 x attack-event match rate x (1 - false-alarm rate) + 0.2 x (1 - false-alarm rate) + 0.1 for the right logsource + 0.1 for the right technique tag.

| Task | Test n, new score | Pool (train items) | Split RL / S2 / S1 | Licensed source | Recipe |
|---|---|---|---|---|---|
| CVE→Technique (t01) | 118, 44.7 | 346 | 184 / 39 / 123 (70 rows after caps) | CTID Mappings Explorer and attack_to_cve (Apache-2.0), CIRCL (CC-BY-4.0), NVD text | Move the RL items not in the 3,200-prompt GRPO set into Stage 2 as hinted DeepSeek traces, 4 samples each: about 600 rows, 2.5 USD list |
| KQL→Technique (t07) | 300, 43.6 | 1,213 | 634 / 238 / 341 | Azure-Sentinel (MIT) | Same move: about 1,200 rows, 3 USD list. Training has not moved this task (RISTA and new equal base), so the labels may be noisy; low priority |
| SPL→Technique (t08) | 300, 48.5 | 1,516 | 777 / 466 / 273 | splunk/security_content (Apache-2.0) | Same: about 1,500 rows, 4 USD list |
| Sigma rule writing (t19) | 53, 48.8 | 364 | 188 / 109 / 67 | splunk/security_content plus splunk/attack_data logs (Apache-2.0); SigmaHQ is test-only | The failure is over-narrow detection values (diag_gain section 3). DeepSeek writes a rule from the behaviour and sample attack and normal events; keep only rules that our executor scores at 1.0 (verifiable). About 600 rows, 5 USD list |

Contamination for t07, t08 and t19 is checked by rule title and by the dedup module against the CTI test and the t10 and t11 Sigma test files.

## 9. Ranked shortlist for the CTI-15 headline within 1.5 days

| Rank | Build | Rows | List / ledger USD | Expected headline gain | Confidence |
|---|---|---:|---|---|---|
| 1 | AnnoCTR convention rows (section 3, recipe A) | about 8,600 | 0 (template) or 15 / 22 (hinted) | +0.5 to +2.0 | Moderate: failure measured directly, fix inferred from stage-to-stage correlation; existing AnnoCTR rows already failed once; pilot first |
| 2 | Knowledge MCQ distillation, Enterprise pages plus CWE and CAPEC, Mobile and ICS if the download is approved (section 2) | about 5,000 | 20.5 / 31 | +0.4 to +0.85 | Moderate to low: largest teacher gap, but template MCQ did not move technique questions |
| 3 | Mitigation table recall plus scenario rows, t14 volume restored (section 5) | about 7,400 | 22 / 33 | +0.2 to +0.5 | High in direction, small weight |

Sum of central estimates: about +1.8 headline points over the current 72.2 (SE 0.4). If the Baseten credit left is only about 16 USD, run rank 1 as template rows (free), rank 3 steps 1 and 2 (14 USD ledger), and ask for approval before rank 2 and rank 3 step 3 (step 3 is needed on the v4 base, section 5).

Schedule (one Stage 2 retrain, Stage 1 and mid-training unchanged):
- Hours 0 to 4: build rank 1 and rank 3 step 1 (no API) on prod; start the Baseten runs for rank 3 step 2, then rank 2 (about 4 hours of API time in sequence on the shared key). General rows (section 10) on 1 H200 in parallel, about 2 hours.
- Hours 1 to 4: rank 1 pilot (1-epoch Stage 2 with only the AnnoCTR file swapped, 4 H200, about 1 h 20 min, then AnnoCTR held-out and public AnnoCTR scoring). If empty-gold accuracy does not rise or non-empty F1 falls by more than 2 points, drop rank 1 from the main retrain.
- Hours 4 to 6: t20 and t21 checks, dedup against every benchmark and CTI test file, stage overlap check, held-out CVE rescan.
- Hours 6 to 10: Stage 2 retrain from the line A Stage 1 checkpoint on v4 plus the new rows, 2 epochs, 4 H200. The 1-epoch v3c run took 1 h 16 min; with 2 epochs and about 40% more rows, plan on 3.5 hours.
- Hours 10 to 13: dev eval (about 46 min) with the AnnoCTR held-out guardrail and the general floor, then the full public suite (about 1 h 25 min), reported with and without overlap.
- The remaining day is slack for one fix-and-retrain cycle or for RL on the winner.

## 10. Protecting general ability (BFCL 97.0 to 89.8, MATH-500 90.8 to 85.6)

**Diagnosis.**
- BFCL (our harness: function declarations in the user turn, reply `{"tool_calls": [{"name", "arguments"}]}`, BFCL v3 simple, n 400). All 28 parse failures of the new model have one shape: a fenced JSON reply with one extra closing brace after a nested `arguments` object. Wrong answers are 13 (RISTA 12). So the 7.2-point drop is a JSON format fault, not lost tool-selection ability. RISTA has no failure of this kind. The fault grows with Stage 2 exposure: on the same data, BFCL was 93.0 after one Stage 2 epoch and 89.8 after two (decisions.md, Dec 10 21:55 and Dec 11 02:40), while MATH-500 rose from 80.8 to 85.6 over the same step. So mid-training is not shown to be the cause of the BFCL loss; Stage 2 content is at least part of it (mid-training-only results: `outputs/coordinator/cmp/final_mtv2_vs_mtv1.md`).
- MATH-500 (reply `{"answer": "..."}`). Parse failures: 24 new against 7 RISTA, and 22 of them write the worked solution as prose in the reply and then fenced JSON, which the strict scorer rejects; 5 hit the length limit (RISTA 10). Wrong answers: 43 against 29, so part of the loss is real.
- What the general mix holds: mid-training v2 general replay is 30% of reply tokens, all reasoning off, no function-calling domain (coordinator note). SFT Stage 1 has 59,949 general rows, all thinking off: math 11,006 (Cascade-1 and Math-v2, answers end in `\boxed{}` prose), science 11,012, chat 12,551, IF 12,583, conversational agent 7,864 and terminal agent 3,931 (multi-turn, native tool role, 6,989 tool messages), safety 1,002. SFT Stage 2 has 9,515 general rows with reasoning: science 4,641, IF 1,829, chat 1,410, safety 928, conversational agent 704, terminal agent 3, and no math at all. The 25% general token cap kept every science row, part of chat and no math rows (decisions.md: math replies are long), although 2,711 Gemma thinking-on math replies had passed the reply filters. Multi-turn agent rows are dropped by design. Stage 2 has one incidental tool-schema row. RISTA, which kept BFCL at 97.0, had 410 thinking-on math rows and no tool rows.

**Fix inside SFT Stage 2 (all single-turn, thinking on, Gemma 4's own replies, verified):**
1. Math floor: reserve at least 1,500 math rows under the token cap, taking the shortest of the 2,711 kept thinking-on math replies in `outputs/scaleup/sft_stage2/general/general_rows.jsonl` (Nemotron prompts, CC-BY-4.0 or the NVIDIA license).
2. Math with the JSON reply contract: 1,000 prompts from Nemotron Cascade RL-Math (`data/raw/scaleup/general/rl_sources/cascade_rl_math`, CC-BY-4.0; its gold answers are what the RLVR v2 `boxed_exact` rows already use, to be confirmed per row) rendered with the reply contract "return only `{"answer": "..."}`, reasoning in the thinking channel". Gemma generates 4 replies each on 1 H200; keep replies that parse under the strict scorer and match the gold.
3. Tool-call rows: no usable local source exists. The only local rows with tool schemas and gold calls are the 5,241 Cascade-2 multi-domain-RL workbench rows (`agent_ref` workplace_assistant_simple_agent, 27 tools on every row). They are the stateful workplace rows that decisions.md (Cascade 2 RL approval) skipped, so the RLVR v2 approval does not cover them, and their golds need hidden state: in 4,686 rows at least one gold argument value is absent from the user turn, and 555 have no gold call (jq count over the file). Stage 1 agent rows are multi-turn with native tool messages. Proposed source instead: DeepSeek Flash (thinking off, MIT) writes 1,500 synthetic single-turn items, each a small set of 1 to 4 JSON function declarations (with nested object and array parameters, since the fault is in nested `arguments`), a request whose argument values are all stated in the text, and the gold call; a script validates each gold call against its schema. Gemma then answers in the `{"tool_calls": ...}` contract with thinking on; keep exact matches with balanced JSON. Check that no function name or request text overlaps `data/processed/benchmarks/bfcl.jsonl` (BFCL stays test-only). Cost: 1,500 x (300 in + 600 out) = 2.4 USD list, 3.6 USD ledger, 20 minutes.
4. Keep the general share at 25% of trained tokens, with the floors above (math 2,500 rows, tool 1,500) taken first and chat trimmed to fit.
Cost: 2.4 USD list for the tool items, otherwise no API; about 2 hours on 1 H200 for Gemma generation, 30 min on prod for filters. Gate: dev general mean within 1 point of RISTA, BFCL parse failures under 1%, MATH-500 parse failures under 2%.

Fallback that needs no new data: the linear weight merge of the new model with RISTA (w 0.5, 0.7) already planned in decisions.md (Dec 11, 05:30).

## 11. What needs a decision

- Approval for paid Baseten calls past the remaining credit (rank 2, rank 3 step 3, the synthetic tool items and the hinted variants).
- Approval to download ATT&CK Mobile and ICS STIX bundles (MITRE ToU, same as Enterprise) and, optionally, CISA ICS advisories (US government work, excluding advisories named in CKT URLs).
- The user's decision on `misp_galaxy` rows (pending since Dec 10).
- Confirmation that the retrain starts from v4 (no Nebius rows).
