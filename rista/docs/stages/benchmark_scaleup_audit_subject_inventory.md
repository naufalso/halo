# Benchmark scale-up audit: subject check inventory (Phase 1)

Dec 10, 2026. Output folder (not in git):
`$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/subject_inventory/` (called `INV` below).
`INV/READY` exists. No API calls, no GPU, no downloads, no labels. CPU jobs on `prod` only. Repo commit `7541b40`; the
scripts are deterministic. The ones that read data records take `--seed` (default 42) for the record.

## Findings

1. Every training set named in the brief was found, including Stage 1 v3, Stage 2 v3 and the CC-BY-SA Stage 2 set,
   which were built at 11:48 to 12:01 on Dec 10 and are indexed.
2. **Web:** no kept web page or seed carries a date on or after 2025-07-01, and no web seed holds a post-cutoff
   ATT&CK ID. 4,063 of 9,918 web seeds (41%) have no date and were kept on the search end date alone.
3. **ATT&CK:** the `created` date filter did not remove all post-cutoff material. Post-cutoff technique or tactic IDs
   are in 3,469 rows of mid-training v1 (the corpus behind RISTA) and 5,437 rows of `v2d_g30`, and ATT&CK 20.1 text
   newer than 17.1 entered the mid-training seeds.
4. **Post-cutoff CVEs** are almost absent from training: 0 rows in mid-training v1, 1 row in SFT v2, at most 6 rows
   in any training set.
5. Group names and their procedure sentences are in training. ATT&CK group description text was not found verbatim in
   mid-training, SFT v2, Stage 1 main, Stage 2 main, RLVR or the web seeds.

## Files

| File in `INV` | Content |
|---|---|
| `training_sets.json` | name, role, paths, rows, bytes, modified time, per-file counts, which run used it |
| `keys/<set>.json` | distinct `cve`, `ghsa`, `advisory`, `attack_id`, `capec`, `uuid`, `names`, `names_ambiguous` with row counts |
| `raw/<set>.json` | post-cutoff row counts by origin and task, example row ids, undated rows |
| `names_dictionary.json` | 3,345 names and aliases (331 flagged ambiguous) with their source IDs |
| `context.json` | ATT&CK IDs, post-cutoff CVE and ATT&CK lists, description snippets |
| `catalog_stats.json`, `retarget_stats.json` | evidence for the ATT&CK answer |
| `report_tables.md` | all tables below in full |
| `sets.json` | the set definitions (edit this to add a set) |
| `subject_lib.py`, `build_context.py`, `index_sets.py`, `subject_check.py`, `report_tables.py`, `catalog_stats.py`, `retarget_stats.py`, `context_hits.py` | scripts |
| `tests/` | hand-made candidates, `test_subject.py`, dry run on the track files |

Rebuild: `build_context.py`, then `index_sets.py --cpus 8` (job 1893697, 25 sets, under 6 minutes). Each run checks
that the rows indexed equal the non-empty lines of every file. To add one set, add it to `sets.json` and run
`index_sets.py --sets <name>`.

## Training sets

Roles: `training` and `web_seed` count against survival. `external_baseline` and `frozen` are reported in their own
columns. `reference` sets are not training inputs and the join ignores them. Paths are in `training_sets.json`; all
are under `$PROJECT_DIR/workspace/CyberCTI/outputs/` unless shown. "Used by" is as of 12:20 on Dec 10; "none" means no
training run was found by then.

| Set | Role | Path | Rows | MB | Modified (Dec) | Used by |
|---|---|---|---|---|---|---|
| `midtrain_v1_chat` | training | `stage4/midtrain/corpus/v1-chat/` | 169,078 | 280 | 5 23:51 | R3, R5, R6, R9 (RISTA), R10 to R13, RL ck40/ck60 |
| `midtrain_v2d_g30` | training | `scaleup/midtrain_v2/final/v2d_g30/` | 591,333 | 1,628 | 10 10:32 | `..._v2d_g30_full` and `..._full_2ep`, jobs 1893317, 1893743 (running) |
| `midtrain_v2d` | training | `scaleup/midtrain_v2/final/v2d/` | 663,454 | 2,227 | 10 10:23 | none (on the private Hub) |
| `sft_v2` | training | `stage5/compare/r9_data/` | 24,884 | 105 | 6 10:56 | R8, R9 (RISTA), R12, R13; holds all of `v2-tok25` |
| `sft_compare_other` | training | 10 files, `stage4/` and `r6_data` | 179,351 | 976 | 6 12:11 | R1 to R4, R6, R10, R11, R2-v2 variants |
| `rl_r9_dapo60` | training | `stage5/rl/train_data/r9_dapo60/` | 3,021 | 54 | 6 17:16 | RL ck40 and ck60 |
| `sft_stage1_provisional` | training | `scaleup/sft_stage1_provisional/` | 270,386 | 759 | 10 06:34 | none |
| `sft_stage1_final` | training | `scaleup/sft_stage1_final/` | 286,023 | 776 | 10 08:55 | none |
| `sft_stage1_v3a` | training | `scaleup/sft_stage1_v3a/` | 298,357 | 788 | 10 11:03 | none |
| `sft_stage1_v3` | training | `scaleup/sft_stage1_v3/` | 298,178 | 787 | 10 12:01 | none |
| `sft_stage1_annoctr_cc_by_sa` | training | `sft_stage1_v3a/` CC file | 4,243 | 4 | 10 11:03 | none (provisional, final and v3a files are identical) |
| `sft_stage1_v3_annoctr_cc_by_sa` | training | `sft_stage1_v3/` CC file | 3,025 | 3 | 10 12:01 | none |
| `sft_stage2_ts25` | training | `scaleup/sft_stage2/final/cti_traces_ts25-tok25/` | 59,860 | 387 | 10 08:39 | none |
| `sft_stage2_v3a` | training | `.../cti_traces_v3a-tok25/` | 69,523 | 434 | 10 10:47 | none |
| `sft_stage2_v3` | training | `.../cti_traces_v3-tok25/` | 69,893 | 436 | 10 11:48 | none |
| `sft_stage2_cc_v3` | training | `scaleup/sft_stage2_cc/final/cti_traces_v3/` | 1,676 | 8 | 10 11:49 | none |
| `rlvr_v2_b` | training | `scaleup/rlvr_v2_final/b/rlvr_v2_items.jsonl` | 22,363 | 135 | 10 09:25 | 384-row sample in smoke runs, jobs 1893972, 1893973 (running) |
| `web_seeds` | web_seed | `scaleup/web/full/raw_local_never_publish/seeds*.jsonl` (5 files) | 26,373 | 203 | 10 10:05 | input of the web rewrites in mid-training v2 |
| `midtrain_v2_seeds_v2c` | web_seed | `scaleup/midtrain_v2/raw_local_never_publish/seeds_all_v2c.jsonl` | 332,078 | 607 | 10 08:40 | seed text of v2c |
| `midtrain_v2_seeds_v2d` | web_seed | `.../seeds_all_v2d.jsonl` | 334,265 | 628 | 10 10:05 | seed text of v2d and `v2d_g30` |
| `redsage_conv` | external_baseline | `$PROJECT_DIR/workspace/external/redsage_conv/halo/` | 43,282 | 296 | 6 22:40 | `rsconv` and `rsconv_off` comparison runs |
| `frozen_train_dev` | frozen | `data/processed/stage3/2025-07-01/` (40 files) | 364,418 | 617 | 10 06:07 | source of the SFT and RL gold rows |
| `frozen_test` | frozen | same, plus `sigmahq_t10_test`, `sigmahq_t11_test` | 291,328 | 455 | 5 17:58 | evaluation only |
| `midtrain_v1_seeds` | reference | `stage4/midtrain/seeds/seeds.jsonl` | 175,654 | 170 | 5 21:34 | seed text of v1 |
| `web_pages` | reference | `scaleup/web/full/raw_local_never_publish/pages.jsonl` | 9,491 | 173 | 10 10:01 | every fetched page, dropped pages included |

Sources for "used by": `docs/stages/rista_reproduce.md` lines 11-19, 32-58; `outputs/stage5/compare/recipes.md`
lines 47-66, 131-192, 210-296, 330-427, 429-481; `outputs/stage5/rl/log.md` lines 170-188; `docs/worklog.md` lines
1536-1575 and 1606-1608; each run's `.joblogs/run_meta.json` and `config.yaml`; the smoke configs
`configs/train/halo/stage5_rl_rlvr2_smoke_{grpo,sdpg}.yaml` at commit `3231239`.

Notes on resolution:

- **v2c was not used by any model.** No run `config.yaml` under `outputs/stage5/compare/` and no file under
  `configs/train/` (subfolders included) names it,
  and the mid-training v2 training jobs in Slurm accounting since Dec 9 (1892160 cancelled, 1893317, 1893743) all
  use `v2d_g30`. The v2c mix is not indexed; its seed file is.
- The brief's web seed glob `seeds_tranche*.jsonl` matches three files on disk. They are indexed together with
  `seeds.jsonl` and `seeds_tier2.jsonl`. `seeds_tier2` is a subset of `seeds.jsonl`; the tranche files add 11 seed ids
  that `seeds.jsonl` no longer holds. Row counts of this set repeat seeds.
- `scaleup/sft_stage1/` (no suffix) holds only post-cutoff lists, no built set.

## Key counts per set (distinct values)

| Set | CVE | GHSA | AA advisory | ATT&CK G/C/S | CAPEC | UUID | Names | Ambiguous names |
|---|---|---|---|---|---|---|---|---|
| `midtrain_v1_chat` | 85,320 | 2 | 0 | 973 | 472 | 2,223 | 1,529 | 263 |
| `midtrain_v2d_g30` | 166,896 | 17,979 | 81 | 979 | 475 | 17,162 | 2,735 | 327 |
| `midtrain_v2d` | 166,901 | 17,980 | 83 | 979 | 475 | 17,620 | 2,736 | 327 |
| `sft_v2` | 5,340 | 3 | 2 | 701 | 1,000 | 12,596 | 1,124 | 237 |
| `sft_compare_other` | 7,654 | 5 | 3 | 899 | 1,000 | 18,844 | 1,260 | 250 |
| `rl_r9_dapo60` | 976 | 0 | 0 | 534 | 36 | 2,935 | 729 | 145 |
| `sft_stage1_provisional` | 128,243 | 5,307 | 0 | 920 | 469 | 12,141 | 1,545 | 304 |
| `sft_stage1_final` | 140,090 | 5,320 | 0 | 928 | 469 | 8,150 | 1,547 | 304 |
| `sft_stage1_v3a` | 145,470 | 5,322 | 0 | 928 | 469 | 8,217 | 1,550 | 304 |
| `sft_stage1_v3` | 145,470 | 5,322 | 0 | 928 | 469 | 8,217 | 1,550 | 304 |
| `sft_stage1_annoctr_cc_by_sa` | 10 | 0 | 0 | 16 | 0 | 0 | 548 | 110 |
| `sft_stage1_v3_annoctr_cc_by_sa` | 8 | 0 | 0 | 13 | 0 | 0 | 388 | 86 |
| `sft_stage2_ts25` | 21,597 | 9 | 1 | 996 | 1,027 | 12,042 | 1,464 | 286 |
| `sft_stage2_v3a` | 21,579 | 9 | 1 | 1,001 | 1,027 | 13,819 | 1,492 | 290 |
| `sft_stage2_v3` | 21,600 | 9 | 1 | 1,001 | 1,027 | 13,819 | 1,493 | 290 |
| `sft_stage2_cc_v3` | 6 | 0 | 0 | 3 | 0 | 0 | 279 | 59 |
| `rlvr_v2_b` | 9,929 | 9 | 0 | 886 | 323 | 8,138 | 1,191 | 234 |
| `web_seeds` | 7,012 | 1 | 26 | 34 | 3 | 715 | 1,539 | 270 |
| `midtrain_v2_seeds_v2c` | 173,169 | 18,094 | 99 | 983 | 476 | 33,023 | 2,773 | 324 |
| `midtrain_v2_seeds_v2d` | 173,316 | 18,094 | 104 | 983 | 476 | 33,241 | 2,781 | 326 |
| `redsage_conv` | 460 | 0 | 3 | 520 | 385 | 35 | 786 | 200 |
| `frozen_train_dev` | 188,398 | 71 | 1 | 979 | 500 | 20,158 | 1,582 | 276 |
| `frozen_test` | 128,016 | 161 | 1 | 350 | 61 | 4,865 | 885 | 205 |
| `midtrain_v1_seeds` | 169,820 | 66 | 1 | 978 | 472 | 17,775 | 1,538 | 270 |
| `web_pages` | 16,828 | 13 | 129 | 115 | 4 | 1,958 | 1,817 | 297 |

Matching rules:

- Every string value of a row is scanned, including `id`, metadata and JSON stored inside a string. Field names are
  not scanned. Dash variants are unified and whitespace is collapsed.
- IDs and names need a non-alphanumeric character (or the end of the text) on both sides, so `t01_train_CVE-2018-17908`
  counts. CVE spellings with spaces or underscores are normalised to `CVE-YYYY-NNNN`.
- `attack_id` keeps only G, C and S IDs that exist in ATT&CK 20.1 enterprise. `uuid` (rule ids, Atomic test GUIDs) is
  an extra class.
- Names: every group, campaign and software name and alias of ATT&CK 20.1, plus the misp-galaxy `threat-actor` values
  and synonyms. Each name has a case-insensitive and a case-sensitive row count.
- A name is ambiguous when it is under 4 characters, is a single word listed in `/usr/share/dict/words`, or is one of
  `copy-paste`, `brown fox`, `the mask`, `man1`, `zlib`, `lookback`, `httpclient`, `kevin`, `cutting edge`. This flags
  some real actor names (`Sandworm`, `Cobalt`, `Empire`, `Leviathan`).

## Post-cutoff question

Definitions: cutoff 2025-07-01. A post-cutoff CVE has an NVD `published` date on or after it in
`data/raw/sources/nvd` (fetched Dec 4; 138,239 of 438,161 records). A post-cutoff ATT&CK object has `created` on or
after it in ATT&CK 20.1 (11 groups, 8 campaigns, 79 software, 39 technique or tactic IDs not in 17.1).

### Web collection

**It excluded what it could date. It cannot show that the undated pages are pre-cutoff.**

Filters in `scripts/scaleup_web_collect.py`:

- lines 1094-1095: a URL path dated on or after the cutoff is dropped;
- lines 1188-1220: provider date, URL date, any full or month-year date in the text, or a bare year from 2026 drops
  the page;
- lines 1415-1420: an undated page is kept when its URL came from a search bounded by the cutoff end date;
- lines 1421-1428: a post-cutoff ATT&CK ID or a post-cutoff CVE drops the page.

Counts:

- `report.json` URL filter: 895 URLs dropped for a post-cutoff URL date.
- `page_checks.jsonl`: 6,865 pages kept; 243 dropped for a text date, 247 for a later year, 16 for a post-cutoff CVE,
  2 for a post-cutoff ATT&CK ID. No kept page has a date on or after the cutoff.
- 2,707 of the 6,865 kept pages are undated (`undated_pages.jsonl` has 3,284 lines, dropped ones included), all kept
  by `date_bounded_discovery`.
- Undated seeds: 4,063 of 9,918 in `seeds.jsonl` (41%); 3,993 of 6,526 Tier-2 seeds (61%). No seed in any web or
  mid-training seed file has a date on or after the cutoff.
- Post-cutoff CVEs in web seeds: one ID, `CVE-2023-44354` (1 row of `seeds.jsonl`; also 1 row of `v2d` and
  `v2d_g30`). NVD lists it as Rejected with a 2026-11-05 `published` field. It passes because the NVD loader drops
  rejected records (`src/cybercti/data/nvd.py` lines 387-388) and `cve_ok` then uses the ID year
  (`scaleup_web_collect.py` lines 1787-1790). Before page checks, 316 fetched pages named a post-cutoff CVE.
- Post-cutoff ATT&CK IDs in web seeds: 0.
- Names of post-cutoff ATT&CK entries in `web_seeds` (rows, with repeats across the 5 files): 117 name a group,
  42 a campaign, 485 a software. The page filter checks IDs, not names. A name hit does not show that the text is
  post-cutoff: 93 of the group rows use a name already in the June 30, 2025 misp-galaxy cluster, and the software
  names include long-known malware (RedLine Stealer, SystemBC, Qilin, DCRAT, Vidar). The campaigns named are C0057,
  C0060 and C0061; no web seed names C0058, C0059 or C0062 to C0064. In `seeds.jsonl` alone the counts are 39 group,
  14 campaign and 164 software rows.
- `outputs/scaleup/sft_stage1_v3a/postcutoff/` is not a web check. It lists ATT&CK label exclusions for the Stage 1
  gold rows (2,518 records).

### ATT&CK-derived rows

**Versions.**

- Mid-training v1 seeds read ATT&CK 20.1 and filtered on `created` (`scripts/stage4_midtrain_seeds.py` lines
  336-382, 1222). Tactic tables also came from 20.1 (`rista_reproduce.md` lines 411-416).
- Mid-training v2 catalog seeds read 20.1 text with 17.1 tactic tables (`docs/worklog.md` line 1449,
  `seeds_catalogs/report.json` line 5). The worklog line calls these seeds "ATT&CK 17.1"; the report line names 17.1
  as the pre-cutoff bundle only, and the seed text matches the v1 seeds (see "Text" below), which came from 20.1.
- SFT v2: frozen Stage 3 train items (built from 20.1, split by date) with post-cutoff exclusions
  (`configs/stage4_sft_v2.yaml` line 107), plus label rows relabelled with the 17.1 table.
- Scale-up Stage 1: catalog rows from 17.1 only (`scripts/scaleup_sft1_catalog.py` lines 1-12); gold rows under the
  17.1 label rules. Stage 2 applies the v2.2 exclusions (`configs/scaleup_sft_stage2.yaml` line 70).

**Were objects and relationships created on or after 2025-07-01 dropped?** As catalog records, yes: the v1 seed
report drops 37 techniques, 79 software and 1 tactic by `created` date and 86 `mitigates` relationships. Post-cutoff
content still entered in two ways.

- **IDs.** 276 of 15,191 `uses` relationships created before the cutoff point at a technique created after it
  (T1685 112, T1685.005 39, T1680 36, T1686 28 and others). Sentinel rules carry current tags. Rows with a
  post-cutoff technique or tactic ID: v1 3,469 (3,112 ATT&CK, 355 Sentinel, 2 NVD), `v2d_g30` 5,437 (4,632, 802, 3).
  TA0112 is in 1,057 rows of v1 and in no row of v2. The v1 tactic leak was already known: `rista_reproduce.md` lines
  411-416 report 6,268 v1 rows by a wider pattern that includes tactic names.
- **Text.** ATT&CK 20.1 descriptions that differ from 17.1 or are absent from it, in the v1 seeds (v2d is the same):
  145 of 668 technique seeds, 12 of 763 software seeds, 2 of 44 mitigations, 3 of 14 tactics, 258 of 1,533 technique
  procedure bundles and 91 of 386 group procedure bundles. These counts show that the text changed; the changes were
  not read for new facts.
- Rows also name 11 G, C or S IDs that were created before the cutoff but are not in 17.1: v1 962, `v2d_g30` 1,784,
  SFT v2 8, frozen train/dev 356. They pass the `created` filter although the last pre-cutoff release lacked them.

**Did group or campaign descriptions (t15 and t18 subjects) enter training?**

- Mid-training seeds exclude all group and campaign descriptions (`stage4_midtrain_seeds.py` lines 376-379).
- All 178 t15 description items are in `frozen_test`. No training set has a t15 description row.
- A search for the first 90 characters (cut at a word) of the 248 ATT&CK 20.1 group and campaign descriptions found
  no hit in mid-training, SFT v2, Stage 1 main, Stage 2 main, RLVR, web seeds or v2 seeds. Hits are only in AnnoCTR
  NER (t20) rows for campaigns (frozen train/dev 12, Stage 1 CC 10 and v3 CC 7, Stage 2 CC 3) and in RedSage-Conv
  (4 rows, G0051 and G0061). The search does not detect paraphrase.
- The subjects themselves are in training. Procedure-bundle rows: t15 71 in SFT v2, 109 in Stage 1, 224 in RLVR;
  t18 dossiers 7, 29 and 67. Stage 1 also has 374 group alias rows, and mid-training holds group procedure bundles.

### Rows naming post-cutoff objects, per set

"Group or campaign" counts rows that name a post-cutoff group or campaign by ID, or by a non-ambiguous name that no
older ATT&CK object uses. "By ID" is the stricter test.

| Set | Post-cutoff CVE | Group or campaign | of which group by ID | Campaign by ID | Software (any) | Technique or tactic ID |
|---|---|---|---|---|---|---|
| `midtrain_v1_chat` | 0 | 12 | 0 | 0 | 204 | 3,469 |
| `midtrain_v2d_g30` | 1 | 107 | 0 | 0 | 752 | 5,437 |
| `midtrain_v2d` | 1 | 110 | 0 | 0 | 814 | 5,437 |
| `sft_v2` | 1 | 13 | 6 | 2 | 21 | 35 |
| `sft_compare_other` | 6 | 97 | 39 | 20 | 207 | 349 |
| `rl_r9_dapo60` | 0 | 0 | 0 | 0 | 84 | 13 |
| `sft_stage1_provisional` | 0 | 7 (all false) | 3 (all false) | 0 | 58 | 9 |
| `sft_stage1_final`, `v3a`, `v3` (each) | 0 | 7 (all false) | 3 (all false) | 0 | 57 | 9 |
| `sft_stage1_annoctr_cc_by_sa` (v3a, v3) | 0 | 0 | 0 | 0 | 12, 2 | 0 |
| `sft_stage2_ts25` | 2 | 16 | 8 | 3 | 35 | 38 |
| `sft_stage2_v3a` | 2 | 24 | 10 | 7 | 49 | 40 |
| `sft_stage2_v3` | 2 | 24 | 10 | 7 | 50 | 40 |
| `sft_stage2_cc_v3` | 0 | 0 | 0 | 0 | 14 | 0 |
| `rlvr_v2_b` | 1 | 0 | 0 | 0 | 141 | 60 |
| `web_seeds` | 3 | 144 | 0 | 0 | 485 | 0 |
| `redsage_conv` | 0 | 0 | 0 | 0 | 18 | 0 |
| `frozen_train_dev` | 10 | 0 | 0 | 0 | 311 | 1,375 |

- In SFT v2 and Stage 2 v3a, post-cutoff ATT&CK object IDs sit only in the assistant reasoning (teacher traces), never
  in a prompt (`catalog_stats.json`). The same holds for their post-cutoff CVEs. Technique IDs differ: 28 of the 35
  such SFT v2 rows have the ID in the user prompt, mostly t19.
- The 7 Stage 1 group rows were read (in v3; the builds share the counts). The 3 ID hits are hotel guest numbers in
  general chat (`G1051`, `G1055`, `G1056`). The 4 name hits are ordinary English ("the gentlemen", "gold feather").
  Group name hits in other sets were not read, so treat by-name counts as upper bounds.
- `frozen_train_dev` has 7 post-cutoff CVEs in 10 rows dated before the cutoff: NVD text that cites them (t04, t05),
  current Splunk detections (t08) and one ATT&CK sentence (t12 to t14). `rlvr_v2_b` has one of them
  (`CVE-2025-59287`) in a prompt.

## Join script

```sh
cd $PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/subject_inventory
sbatch --account=$SLURM_ACCOUNT --partition=prod --cpus-per-task=8 --mem=64G --time=02:00:00 --output=logs/join-%j.out \
  --wrap="cd $PWD && $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python -B subject_check.py \
    --candidates ../track_*/candidates.jsonl --out <new folder> --cpus 8"
```

Input: the shared candidate format. `track`, `task`, `source`, `candidate_id` and `subject` are required; an unknown
subject key stops the run. IDs are read from the index. Names and strings outside the dictionary are scanned for in
every set (case-insensitive, whole word) and cached in `<out>/scan_cache.json`.

Output: `per_candidate.jsonl` (hits per set with key and row count), `summary.md` and `summary.json` (per track, task
and source, and candidates hit per set).

| Column | Meaning |
|---|---|
| `survivor` | has at least one key, and no ID, string or non-ambiguous name hit in any `training` or `web_seed` set |
| `survivor_strict` | also no case-sensitive hit of an ambiguous name |
| `survivor_content_only` | has a non-name key and no hit on `cve`, `ghsa`, `advisory`, `attack_id`, `capec`, `uuid` or `strings` (names ignored) |
| `survivor_incl_external` | `survivor` and no hit in `redsage_conv` |
| `survivor_and_not_in_train_dev` | `survivor` and no hit in `frozen_train_dev` |
| `no_subject_keys` | nothing to check; never counted as a survivor |
| `no_content_keys` | only names (or nothing) |
| `declared_frozen` | the candidate's own `in_frozen_split` is not `none` |
| `key_hit_frozen_train_dev`, `key_hit_frozen_test` | a key appears in our own splits |

Points for the combined join:

- Survival counts every scale-up build, including those no model has trained on. The per-set table in `summary.md`
  shows which set removes candidates.
- The join checks only the keys a candidate lists. It does not add aliases for an `attack_id`, so actor candidates
  need every alias in `names`. An actor whose only name is ambiguous needs `survivor_strict` or a manual look.
- Known false hits: an actor candidate for G1051, G1055 or G1056 hits Stage 1 guest numbers, and the names
  "the gentlemen" and "gold feather" are not flagged ambiguous. Read `hits` in `per_candidate.jsonl` before dropping
  such a candidate. Other G, C or S shaped codes in general rows can collide the same way.
- Post-cutoff CVE candidates hit `frozen_test` because t04 to t06 test hold post-cutoff CVEs.
- Test: `tests/candidates.jsonl` and `tests/test_subject.py` pass on the final index, including underscore ids, loose
  CVE spellings, JSON inside a string and agreement between the scan and the precomputed name counts.
- Dry run on the five track files as of 12:09 on Dec 10: job 1893969, 26,758 candidates, 1,395 terms scanned, 95 s, output
  `tests/dryrun_tracks_with_v3/`. Track files may change after that time, so the combined join should be run again.

## Gaps

- Models trained on MINERVA's data (R1-DART, R2-DART, `rl_r9_minervagrpo60`) are not checked: their files were not
  opened.
- Base model pretraining is outside any of these checks.
- The check sees IDs and names. A rewrite that drops both is not found.
- The dictionary covers ATT&CK enterprise only (no ICS or Mobile) and only the misp `threat-actor` cluster.
- Not indexed because no run uses them: mid-training `v1.1`, the v2c mix, pre-assembly and pre-token-cap Stage 2
  files, `rlvr_v2_final` build a, the web pilot documents and the raw general generations. Add any of these to
  `sets.json` before it is used for training.
- A set built or changed after Dec 10 12:07 needs `index_sets.py --sets <name>`.
