# Stage 4: Data augmentation

## Plan

Days: Fri Dec 4 to Sun Dec 6.

Output: Mid-training corpus (Fri to Sat); SFT traces (Sun).

Goal: SFT data frozen on the Hub by Sun Dec 6 about 08:00 (UTC+4), so SFT starts Sunday morning, with the Stage 5 RL prompt list ready at the same time. Mid-training (branch B) runs in parallel and joins the recipe only if it beats the main path at the Sunday gate.

## Status

### Stage 4 complete (Dec 8)

All Stage 4 work is on this branch. The worker branches `stage4-general`, `stage4-hints` and `stage4-midtrain` were merged earlier; `stage4-sft-v2` (SFT v2.2, v2.2hC, corpus v1.1) and `stage4-teacher` (teacher and hinted teacher runs) were merged on Dec 8. Only `docs/worklog.md` conflicted, and both sides were kept; entries from the two worker branches therefore sit at the end of the worklog, out of time order.

Data frozen on the private Hub, with manifest entries in `data/manifests/datasets.yaml`:
- `RISys-Lab/CyberCTI-SFT` at `5d4168b` (v1, v1-large, RL candidates v1), `7e66c98` (v1-tok25, v1-large-tok25, and v2-tok25, v2-large-tok25 and v2-wide-tok25) and `de165d5` (v2-full-tok25 and the v2.1 tok25 variants).
- `RISys-Lab/CyberCTI-Midtrain` at `6a0d4d9` (corpus v1, 169,078 rows).

Kept local only, not on the Hub: SFT v2.2 and v2.2hC, corpus v1.1 and its chat rendering, teacher and hinted teacher outputs under `outputs/stage4/`.

Which data the models used is a Stage 5 record. RISTA (R9) trained on `v2-tok25` (Hub `7e66c98`) plus 9,013 thinking-off label rows built in Stage 5 (`outputs/stage5/compare/r9_data/sft_train.jsonl`, `scripts/stage5_r9_combined.py` on `stage5-compare-train`), after mid-training (R3) on the chat rendering of corpus v1 (`v1-chat`, local only). That combined file is not on the Hub yet; it has to be frozen there before any public release.

This branch also carries the coordinator's Stage 5 worklog entries and a few small Stage 5 result files under `outputs/stage5/compare/`, because the Stage 5 work was coordinated from this worktree. The Stage 5 code lives on the `stage5-*` branches. The previously tracked `outputs/` records (specs and Stage 5 comparison files) now live on branch `stage5-outputs-archive` and on local disk.

### PR review fixes and a known leak in corpus v1 (Dec 8)

A code review of PR #5 (`outputs/review/pr5_agy_review.md`, local) found 3 blockers and 9 important issues. Fixed on this branch: the push script stamped the wrong row counts and commits into the `*-tok25` manifest entries (B2; entries repaired, and the RL candidates entry's commit too); the mid-training seed builder took tactic names and links from ATT&CK 20.1 (B3); the v1.1 cleanup only dropped definite hits from two sources (B3); decontamination patterns that match no files now fail (I1); Stage 4 Slurm scripts use the submit directory (I2) and source `.env` under `set +u` (I8). The other findings are open.

Corpus v1 and its chat rendering, which R3, R5, RISTA (R9) and the other mid-trained runs used, contain post-cutoff ATT&CK 20.1 tactic content: 6,268 of 169,078 chat rows (3.7%) match a definite pattern of `stage4_tactic_audit.py`, almost all from the ATT&CK STIX source (1,057 rows name TA0112, 1,461 "Defense Impairment", 4,346 pair TA0005 with "Stealth"). Corpus v1.1 has 1 such row left. The counts and file paths are in `outputs/review/pr5_fix_worker_report.md` (local). The Hub copy at `6a0d4d9` is the leaky v1 corpus; it stays as the record of what RISTA trained on. Any public claim about RISTA's time split should state this leak.

### Dec 6 phase: MINERVA baseline, SFT scale-up, comparison (started 06:45)

The user answered the open decisions at about 06:30 (Dec 6) and went back to sleep:
1. Our data must beat MINERVA. Train Gemma on MINERVA's data as a baseline on free local GPUs; our data should give a clearly larger gain while keeping general skills. Scale up, or use a smaller high-quality set if that gains more.
2. Scale SFT up so the train split is covered; a strong teacher and resampling t14 with the mitigation list are both fine.
3. Mid-training facts are fine when other sources support them. Firecrawl and Tavily credits may expand the sources, with every query recorded and no benchmark leakage. Private Hub pushes are allowed at any time.
4. Build SFT v2 from r2.
5. API caps: 50 USD each for Mistral, Nebius and Meta (an OpenAI key may follow).
6. Try every training variant on local GPUs and compare; use fewer CPUs per GPU, since fair share counts CPUs.
Deadline: compared results today for an initial PoC report due Dec 7 15:59.

MINERVA data (repo `Athena-Software-Group/minerva` at `6e19415`, no licence), downloaded to `$PROJECT_DIR/workspace/external/minerva_baseline/raw/` and checked against the LFS sha256:
- `minerva_base_train.parquet`: 32,000 RL train items over 16 tasks; `minerva_base_dev.parquet`: 1,200 dev items.
- DART SFT `train_v2_from_llama8b_direct_from_v3_cap200_seed.parquet`: 64,000 rows, 2 accepted replies for each train item, all with reward 1.0. Replies come from Llama 8B: 47,164 `guided_fill` (generated with the gold answer as a guide), 16,807 plain, 29 direct gold answers; 63% of rows used a hint. Short reasoning (median about 370 characters) and a final answer line in `\boxed{}` or `Answer:` form.
- So DART covers its whole train split by gold-guided generation, the method our decoy control rejected (Dec 5, 22:50). The comparison tests whether that coverage beats our verified traces.
- Fence: baseline and evaluation only. Not in git or on the Hub, never mixed into our data, no published weights. The project rule in `docs/06_data_sources_and_licensing.md` (MINERVA data test only) is overridden for this baseline arm only, on the user's explicit request.

Workers (specs in `outputs/stage4/analysis/specs/`, common rules in `common_rules.md`):
- T (`CyberCTI-s5-train`, `stage5-compare-train`): DART to Halo rows, overlap report, recipes fixed before results (R1 the preview LoRA recipe, R2 full fine-tune on 4 H200), runs on DART, `v1-tok25`, `v1-large-tok25`; up to 4 GPUs, 40 GPU hours.
- Eval worker (`CyberCTI-s5-eval`): adds MINERVA dev (their prompts and reward code), AthenaBench and CTIBench, keeps `outputs/stage5/compare/table.md`; up to 3 GPUs, 20 GPU hours.
- V (`CyberCTI-s4-v2`, `stage4-sft-v2`): multi-run builder, r3 sampling of the rest of t06, t12, t13, t14, t14 with the mitigation catalog in the prompt, SFT v2; up to 4 GPUs, 24 GPU hours.
- W (`CyberCTI-s4-teacher`, `stage4-teacher`): teacher traces for never-solved items (DeepSeek on Nebius up to 45 USD, Mistral up to 25 USD; no Llama outputs because of the licence terms on training other models).
- Mid-training web expansion (Firecrawl, Tavily) comes after the first comparison results.

### Stage 4 closed (Dec 6, 01:15; PR #5 to `main` open, not merged)

Frozen on the Hub (private, RISys-Lab):
- `RISys-Lab/CyberCTI-SFT` at `5d4168b739c5f15fefc9c7e91cf464b6f7b4ce7e`. Built at git `71c35a6` (clean tree); every file was downloaded back and matched.
  - `sft/v1/train.jsonl`: 8,046 rows. 6,035 CTI traces (up to 1 trace per item solved 6 to 8 times, 2 below) and 2,011 general rows (capped at 25%).
  - `sft/v1-large/train.jsonl`: 16,207 rows. 13,821 CTI traces (up to 4 per item) and 2,386 general rows.
  - `rl/v1/rl_candidates.jsonl`: 9,283 train items, none with an SFT row.
- `RISys-Lab/CyberCTI-Midtrain` at `6a0d4d9e6d4b47c9b9ba225701c85a578086eaf3`. `midtrain/v1/`: 169,078 rows, 50.69M tokens of plain-text rewrites, not judged row by row.
- Manifest entries are in `data/manifests/datasets.yaml`, and the new sources are in `sources.yaml`.

Checks on both SFT versions:
- 13-gram decontamination against every benchmark and CTI test file: v1 lost 165 rows, v1-large 411.
- Rows whose prompt names a test CVE were dropped (63 in v1).
- Record-ID check of the 200 strongest prompt-inclusive overlaps: none shares a record ID.
- Format: every row ends in an assistant turn with non-empty reasoning, and every message dict has exactly role, content and reasoning.
- Tests: 295 pass when run against the main checkout's data. 29 fail in this worktree only because `data/raw` and `data/processed` are not in it.

General rows (worker D):
- Prompts come from Nemotron math, stem and chat; the replies are Gemma's own, with thinking on.
- Math answers were checked against the reference.
- Stem keeps only the 128 rows whose answer matched a reference. Unchecked stem rows were dropped because about a quarter of the checkable ones were wrong.
- I read a 100-row chat sample myself.

Left for the user (morning of Dec 6):
0. Which SFT file to train on. The 25% cap on general rows counts rows, not tokens. General math replies are long (about 9,500 tokens each), so general rows are 61.8% of trained tokens in v1 (math alone 52.5%) and 49.1% in v1-large (`outputs/stage4/analysis/token_share.txt`). Decision 4 meant 20 to 30% of the mix. The Hub revision stays as frozen. Token-capped variants exist locally (`scripts/stage4_token_cap.py`, commit `7a8890a`, under `outputs/stage4/sft_final/`). They keep every CTI row and all chat and checked stem rows, then math rows in seeded hash order up to the cap:

   | Variant | Rows | Trained tokens | General share | Math rows kept |
   | --- | --- | --- | --- | --- |
   | `v1-tok25` | 6,923 | 11.13M | 25% | 86 |
   | `v1-tok30` | 7,006 | 11.93M | 30% | 169 |
   | `v1-large-tok25` | 15,109 | 22.21M | 25% | 339 |
   | `v1-large-tok30` | 15,269 | 23.80M | 30% | 499 |

   The chosen file goes to the Hub as a new version with a manifest entry. The Stage 5 bake of the frozen files: 0 rows dropped at 16,384; v1 23.56M tokens, v1-large 36.20M.
1. t14 (mitigations) has only 15 SFT rows. Gemma names mitigation IDs wrongly in 95% of its passing replies, and the catalog filter drops those replies. t14 still has 1,000 RL candidates. Options: traces from a teacher model, or a resample with the mitigation catalog in the prompt.
2. Mid-training corpus:
   - Stage 5 recommends training it as chat turns. A local chat rendering exists at `outputs/stage4/midtrain/corpus/v1-chat/` (not on the Hub).
   - Under that rendering the model learns to state each reply's facts from the title alone. That makes the unsupported statements (23.2% of rows in a 10k sample, 48% of analysis rows) more harmful.
   - Choose between the full judge of analysis and lesson rows (about 23 USD, command below) and dropping the analysis form. Whether mid-training runs at all is a Stage 5 decision (D9).
3. SFT v2:
   - r2 sampling (19,137 new items of t04, t05, t06, t12, t13 and t14, 4 replies each) is done. Pass statistics are in `outputs/stage4/analysis/r2_stats.txt`.
   - Building v2 from r1 and r2 needs multi-run support in the builder.
4. The teacher pilot solved 33 of 200 never-solved items (about 100 USD to scale up).
5. Public SFT datasets beyond the Nemotron prompts (not used).

Preview SFT run (Dec 6, 03:43 to 04:45; eval worker in `CyberCTI-s5-eval`, branch `stage5-eval-harness`, commit `6163a6c`, not pushed). One attention-only LoRA epoch on `v1-tok25` (98 steps, 23.5 min on 1 H200, loss 0.354 to 0.318), scored with merged weights on the Stage 3 dev sets (300 items per large task, 3 seeds) against the base model under identical settings. Dev mean over 17 tasks 0.4746 against 0.4689 (+0.0057, 2 SE 0.0127, not separated); t06, t12 and t13 up beyond 2 SE, none down; general slice 0.906 against 0.899. Parse failures 9 of 6,986 replies against 5 for base. A probe showed the merged weights match transformers plus the adapter, so the merge route is faithful; vLLM's own LoRA loading misses the shared K=V delta on Gemma 4's full-attention layers and needs the worker's patch. One seed, one epoch, small adapter: a check of the data and the pipeline, not a result. Tables: `outputs/stage5/eval/README.md` and `outputs/stage5/eval/format_failures_preview.md`; adapter `outputs/stage5/preview/sft_v1tok25_lora_r2/checkpoint-98`. About 2.9 GPU hours in all.

### Handoff to the Stage 4 orchestrator (Dec 5, 20:30)

The Stage 4 orchestrator owns this stage from here, in the worktree `$PROJECT_DIR/workspace/CyberCTI-stage4` on branch `stage4-data-augmentation` (based on `main` at `5c6a850`, the Stage 3 merge). It runs A, F and G itself and gives B, D and E to Orca workers in their own worktrees on /dpc. Workers write only new files; only the orchestrator edits this file and `docs/worklog.md`. Follow AGENTS.md: plan first and wait for the user's approval, nothing on the login node, `--account=$SLURM_ACCOUNT`, CPU jobs on `prod`, GPU jobs on `gpu`, and ask before installs, downloads, job submissions or cancellations, paid API calls, deletions, commits and pushes.

**Running now: sampling run r1.**
- Selection job `1851788` (done) at commit `53263b9`: `configs/stage4_sampling.yaml`, `scripts/stage4_select_items.py`. 18,662 frozen train items (up to 2,000 per task, seed 42; no gold answer above 5% of a budgeted task; no t06 assigner above 25%) in 8 shards. Input: the frozen `tasks/*_train.clean.jsonl`, copied to `$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01` (not in git; sha256 checked against `data/manifests/datasets.yaml`).
- GPU array `1851789` (8 x 1 H200, 8 h limit): `scripts/slurm/stage4_sample_gemma.sbatch`. Gemma 4 26B-A4B at `4d7ae49` on vLLM, 8 replies per item, temperature 1.0, top_p 0.95, top_k 64, thinking on, max 16,384 tokens, scored as they arrive. Output: `outputs/stage4/sampling/r1/shard_XX-1851789_X/` (`predictions_seed42.jsonl` when done, `.partial` before). Expected end about 21:00.
- Provisional statistics at about 76% of the replies: `outputs/stage4/analysis/pass_stats_partial.txt` (script `s4_pass_stats.py` next to it). Recompute on the finished files with only items that have all 8 replies.
- Known issue: the 8 array tasks ran `git status` at the same moment and left a stale `index.lock` for this worktree (19:16:23). Future job scripts should call `git --no-optional-locks status`.

**r1 result (Dec 5, 20:45).** All 8 array tasks finished in about 1 h 25 min; all 18,662 items have 8 replies (284M completion tokens, about 25M per H200 hour). Statistics: `outputs/stage4/analysis/final_stats.txt` and `joint_stats.txt` (scripts `s4_pass_stats.py --complete`, `s4_keep_stats.py`). Kept traces as approved: 8,248 before caps, 6,614 after the 5% answer cap, 3,612 after the 12% task cap. The 5% answer cap cannot hold on small tasks with few distinct answers (t01 keeps 8 of 98). Trace length p99 about 7,000 tokens, max 12,293. The cap rules and the t18 precision go back to the user.

**Progress (Dec 5, 21:15).** Approved at about 21:00: answer cap 25% on tasks sampled whole (5% on the others), task cap 20%, t18 precision 0.9, t07 to t09 by the 50/50 split, the Nemotron chat set with filters. A built: `outputs/stage4/sft/v1/` (6,487 CTI traces, hint quota 648, 1,622 never-solved items for B). F built: `outputs/stage4/rl/v1/rl_candidates.jsonl` (9,283 items). Code in `src/cybercti/data/stage4.py`, `scripts/stage4_build_sft.py`, `scripts/stage4_rl_prompts.py`, `configs/stage4_sft.yaml`, not yet committed. Workers B (hints, local part), D (general) and E (mid-training) run in worktrees `CyberCTI-s4-hints`, `-general`, `-midtrain`. Open with the user: commits, the teacher pilot, the judge, the hint budget split.

**Progress (Dec 5, 21:35).** Committed `ac1e331` (A, F) and `33d2f51` (G). Hints go only to the weak tasks (`hint_tasks` in `configs/stage4_sft.yaml`): quota 259, list `outputs/stage4/sft/v2/never_solved.jsonl` (647 items); CTI traces and RL candidates unchanged (same sha256 as v1). G dry run on the CTI traces alone removes 92 of 6,487 rows by the 13-gram check (details in the worklog). Judge for B: Kimi-K3.1-Pro on the HF router (calibration cap 3 USD). Judge for E: DeepSeek V4.1 Flash 1017, on Mistral once the user adds a key, else the HF router. The `CyberCTI-stage3` worktree was emptied at 21:28; raw sources now come from `$PROJECT_DIR/workspace/CyberCTI/data/raw`. Correction to decision 4: the "100 random rows" read is Halo's judges; the orchestrator reads D's sample itself. The masked-answer check on hinted traces is unproven; B adds decoy hints as a control and the check stays a measurement until the control passes.

**Progress (Dec 5, 22:40).** User approved: Hub push of v1 to private `RISys-Lab/CyberCTI-SFT` at about 07:30; a Gemma fallback on the HF router (cap 25 USD, after a 2-hour queue wait); hinted traces in v1 only if the decoy control and the judge calibration pass by 05:00; Mistral, Nebius, Meta and White Circle keys in `.env`, preferred over the HF router. Judges: Kimi-K3.1-Pro on Nebius for B, DeepSeek V4.1 Flash on Mistral for E. Teacher pilot (DeepSeek V4 Pro and V4.1 Flash on Nebius, cap 10 USD) after B's calibration; nothing from it enters v1. E runs the full mid-training generation with thinking off (about 54M tokens).

**Progress (Dec 5, 22:50).** No hinted traces in SFT v1: in B's smoke2 Gemma adopted every decoy hint (48 of 48 decoy replies pass), and neither the leak filter nor masked recovery separates gold from decoy, so the user's decoy-control condition fails. B measures whether the judge separates gold from decoy arguments and runs the teacher pilot; neither enters v1. SFT v1 is CTI traces plus general rows. Mid-training judge calibrated (20 of 20 planted errors caught); a 10,000-row sample is judged next. Stage 5 asked to hold the corpus at about 54M tokens while it explains the high raw-text loss; E adds title and qa fields so rows can be wrapped as chat.

**Progress (Dec 5, 23:26).** The user asked for more data for a generalist CTI model and left Stage 4 to the orchestrator overnight (finish, push, open the PR, then Stage 5 locally). SFT is frozen in two versions: v1 (configs/stage4_sft.yaml) and v1-large (configs/stage4_sft_large.yaml, up to 4 traces per item); both drop rows whose prompt names a test CVE and never use a reply whose reasoning misnames a catalog entry. r2 sampling (19,137 new items, 4 replies) runs for SFT v2. Mid-training corpus/final: 169,078 rows, 50.69M tokens, unjudged; the full judge of analysis and lesson rows waits for the user: `cd $PROJECT_DIR/workspace/CyberCTI-s4-midtrain && MODE=full RUN_NAME=final ONLY_FORMS=analysis,lesson CONFIRM=1 MAX_COST_USD=30 CONCURRENCY=16 REUSE=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/judge/r1/judged.jsonl APPLY=1 INPUT_RUNS="r1 r2" SPLIT_RUNS=r2 sbatch --time=03:00:00 --mem=16G scripts/slurm/stage4_midtrain_judge.sbatch`.

**Progress (Dec 5, 23:40).** Worker branches `stage4-hints` (B) and `stage4-midtrain` (E) are merged into this branch.
- Catalog filter: B's check on all 35,760 passing r1 replies flagged 4,481 (12.5%) whose reasoning gives a catalog ID another entry's name (`outputs/stage4/hints/catalog_check/allpass_summary.md`). Both SFT configs now set `catalog_flags` (commit `65c8f3a`). Rebuilt CTI traces before assembly: v1 6,211 (`outputs/stage4/sft/v1-frozen`), v1-large 14,283 (`v1-large-frozen`). The RL candidate list is unchanged (same sha256, 9,283 items).
- t14 (mitigations) loses almost everything: 526 of 555 passing replies are flagged, so about 28 traces remain. I read 18 flagged replies: the flags are real misnamings, not list adjacency. The t14 prompt gives no catalog, and Gemma names IDs from memory, for example "M1038 (Software Configuration)" (M1038 is Execution Prevention) and "M1038: Network Segmentation" (that is M1030), while the final answer is still right. t14 still has 1,000 RL candidates (unsampled train items; "SFT-only" means all sampled t14 items go to SFT), so RL can teach it, but SFT barely does. Open for the user: t14 traces from a teacher, or a resample with the mitigation catalog in the prompt.
- Mid-training corpus v1 pushed to private `RISys-Lab/CyberCTI-Midtrain` at `6a0d4d9e6d4b47c9b9ba225701c85a578086eaf3` (`scripts/stage4_push_midtrain.py`, commit `4064470`; every file downloaded back and matched; 4 entries in `data/manifests/datasets.yaml`, commit `fc73467`). The user's Hub approval named the SFT repo; I pushed this second private repo under the overnight instruction to finish Stage 4. Unjudged; the card states the 10k-sample result.
- Stage 5 found why raw-text loss is high (vLLM, plain transformers and Halo agree): the instruction-tuned model scores plain text badly (plain English about 6.7 nats per token) but its own chat turns well. On 32 rows of sample64_r1, reply loss by form (qa, lesson, analysis, paraphrase) is 0.10 to 0.22 with the original generation request (close to copying), 2.1 to 3.0 with a title-only request, and 4.2 to 5.4 as plain text. Stage 5 recommends training the corpus as one chat turn per row (a short varied request built from title and form, the rewrite as the thinking-off reply, loss on the reply only); no new generation is needed. The corpus format is on hold until Stage 5 sends the render spec, and mid-training itself is the user's decision (D9). With title-only requests, unsupported statements in the rewrites become facts the model learns to state from memory, so the full judge or dropping the analysis form matters more under this rendering.
- Stage 5 eval harness: an Orca worker (`ctx_b09335b5fab0`, worktree `$PROJECT_DIR/workspace/CyberCTI-s5-eval`, branch `stage5-eval-harness`) builds dev-set scoring of LoRA and full checkpoints on 1 H200 at a time, at most 6 GPU hours, behind the Stage 5 session's own jobs. Started before the Stage 4 PR because it uses otherwise idle time and touches nothing of Stage 4.

**Decisions approved by the user (Dec 5, about 20:30).**
1. Pass rules for SFT traces, by task:
   - Single-answer tasks (t01 to t03, t07 to t09, t12, t15, t16, t19): score 1.0.
   - CVSS (t05, t06): exact vector only. Lower scores can sit below the constant-answer floor (t06 floor 0.843, D10).
   - Set tasks (t04, t13, t14, t17): no wrong or extra element (`details.precision == 1.0`) and `details.recall >= 0.5`. This excludes the padding hedge.
   - t18: every claim supported by its citation (`details.precision == 1.0`) and `details.recall >= 0.5`; relax precision to 0.9 only if too few pass, and record it.
   - Every kept reply also needs `finish_reason == "stop"`, a parsed answer and non-empty `reasoning`.
   - Cap the kept traces by gold answer as well: no gold answer above 5% of a task's kept traces, no t06 assigner above 25%.
2. SFT and RL split, then traces per item:
   - Small tasks (t01, t02, t03, t15, t16, t17, t18, t19): a seeded 50/50 split of the sampled items into an SFT pool and an RL pool; RL pool items never get SFT traces.
   - Large tasks (t04, t05, t06, t12, t13, t14): SFT uses all sampled items; RL prompts come from train items not sampled in r1. For t07 to t09 choose one of the two rules and record why.
   - Traces per item: 1 for items solved 6 to 8 times out of 8, up to 2 (both passing) for items solved 1 to 5 times; no task above about 12% of the CTI traces.
   - After the first SFT checkpoint, resample the RL pool with it (8 replies per item) and pick RL prompts from its mixed groups, with the D10 caps and a rerun of the hedge check.
3. No teacher model in SFT v1.
   - Hint rewrites (STaR style) for never-solved SFT-pool items: Gemma with the gold answer as a hint; drop traces that mention the hint. A judge checks that the reasoning follows from the input, not the hint, because hinted replies always pass the scorer. Cap hint traces at about 10% of CTI traces and about 25% within a task.
   - Optional overnight pilot: about 200 never-solved items, no hint, one or two open models with permissive licenses that return raw reasoning. Report the solve rate and cost; nothing enters the data without the user.
   - Check the Nebius Token Factory and HF router model lists (read-only) for the judge and pilot candidates and propose them to the user. Use Meta and Mistral only as judges until their terms are checked for released data.
4. General data (20 to 30% of the SFT mix): NVIDIA Nemotron prompts only, answered by Gemma itself (thinking on).
   - `nvidia/Nemotron-Post-Training-Dataset-v1` math and stem splits (CC-BY-4.0); math replies kept only when the final answer matches the reference.
   - `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4` (OpenMDW-1.1, prompts from WildChat and LMArena): open, the user decides on the license since OpenMDW-1.1 is not on the allowed list in `docs/06_data_sources_and_licensing.md`. If used, filter personal data and low-quality prompts; judges read 100 random rows.
   - Skip the v1 chat split (LMSYS rows are empty and may not be redistributed), the v1 code split (external prompts) and the gated v2.
   - Stream only a few thousand rows (approved); record each source in `data/manifests/sources.yaml`.
   - 13-gram check against the general benchmarks (MATH-500 and the rest in `data/processed/benchmarks`) as well as every CTI test item.
5. Mid-training (branch B) is kept. Gemma rewrites train-split source records only (same `split_for` keys as Stage 3, filtered before rewriting), checked by a judge, then the 13-gram filter. The rewrites start tonight; the corpus size follows the training speed the Stage 5 smoke test measures, with the recipe's Sunday-noon cutoff.

**Work items.**

| # | Work | Needs | Compute |
|---|---|---|---|
| A | SFT trace builder: decisions 1 and 2, Halo chat format | r1 done | `prod` |
| B | Hint rewrites and judge | A's never-solved list, judge choice | `gpu`, API |
| C | Teacher pilot (optional) | B, user approval | API |
| D | General data from Nemotron | streaming a few thousand rows | `gpu` |
| E | Mid-training corpus (branch B) | judge choice | `gpu`, API |
| F | RL prompt list for Stage 5 | r1 done | `prod` |
| G | Decontamination, assembly, manifest, Hub push | A, B, D (E for branch B) | `prod` |

**Trace format.** Halo renders an assistant turn's `reasoning` (or `reasoning_content`) field into Gemma 4's thought channel. Its Gemma RL recipes pin `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true` (`$PROJECT_DIR/workspace/halo-competition/halo-private/agent-docs/models/gemma4.md`, `agent-docs/data/dataset-formats.md`). Write traces as `{"messages": [<prompt turns>, {"role": "assistant", "content": <reply>, "reasoning": <thinking>}]}` and keep the Stage 3 item id and task in the row. The Stage 5 smoke test (a separate agent, worktree `CyberCTI-stage5`) confirms that SFT with that template trains the thinking and measures training speed for the mid-training size.

**Credits for this stage.** Hugging Face $262 (router and Jobs), Nebius Token Factory $105, Meta API $100, Mistral API $100, OpenRouter $29.67. Modal $200 is held for the Tuesday final Halo run; White Circle $500 is for Stage 5 RL rewards. Local GPUs first while they are free.

## Log

- **2026-12-05:** Worktree and branch created from the Stage 3 branch, moved to `main` at `5c6a850` after the Stage 3 merge. Selection job `1851788` and sampling array `1851789` submitted at `53263b9` (user approved). Decisions 1 to 5 above approved; handoff to the Stage 4 orchestrator.
- **2026-12-06 (branch `stage4-sft-v2`):** SFT v2.2 built after the ATT&CK tactic audit (17.1 rules, t13 tactic rule, catalog check judged against 17.1 and 20.1), mid-training corpus v1.1, and v2.2hC (v2.2 plus worker W's hinted rows, option C). Counts and the per-task changes against v2.1 are in `outputs/stage4/v2/report_v2.2.md`; the worklog entry of 12:25 lists the files. Nothing pushed to the Hub, no manifest entries.
