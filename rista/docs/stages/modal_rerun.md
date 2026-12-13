# Final rerun on Modal (and the HF Jobs fallback)

Status (Dec 10, 17:50; SFT Stage 2 moved from v3 to v3c): the chain follows the Dec 10 cluster recipe in two files, `configs/modal/chain_final_a.yaml`
(mid-training, SFT Stage 1, SFT Stage 2) and `configs/modal/chain_final_b.yaml` (the same with the knowledge
continuation before Stage 1). Dev decides between A and B later. Three data fixes are built (see "Data fixes for the
rerun"). Both chains pass the free planning checks: configs parse, the stage graph resolves, every rerun config equals
its recipe config outside path keys, and the JSONL link with sha256 holds. Nothing was sent to Modal or HF Jobs, and no
paid run has been made. The app and the cost guard were rehearsed earlier on the cluster (results below).
`configs/modal/chain_final.yaml` is superseded and kept for the record.

Blocking the paid run:

1. **Six datasets are not on the Hub.** The chains name them in `pending` blocks:
   `midtrain/v2/g30_postcut`, `midtrain/knowledge_v1/mix_postcut` (B only), `sft_stage1/v3/main_split`,
   `sft_stage1/v3/annoctr_cc_by_sa_off`, `sft_stage2/v3c/data` and `sft_stage2/v3c/annoctr_cc_by_sa`. The Hub config
   `sft_stage1/v3/annoctr_cc_by_sa` is the copy without `reasoning_effort`, which the Stage 1 config cannot train, and
   the Hub Stage 2 configs are v3, not the v3c the cluster configs train. `prepare` and `chain` refuse a dataset
   without a manifest entry. The push specs now exist in `scripts/scaleup_push_hub.py` (configs
   `midtrain_v2_g30_postcut`, `midtrain_knowledge_v1_mix_postcut`, `sft_stage1_v3_main_split`,
   `sft_stage1_v3_annoctr_cc_by_sa_off`, `sft_stage2_v3c`, `sft_stage2_v3c_annoctr_cc_by_sa`) and a dry run staged them
   (Dec 10, `outputs/scaleup/hub_staging/part5`, nothing uploaded). Pushing needs the user's approval; the push then adds
   the manifest entries, after which the `pending` blocks come out of the chains. Files and sha256 are listed below.
2. **RL.** `configs/train/halo/scaleup_rl_v3_grpo.yaml` is on `scaleup-v2` (`f522374`, after this branch forked) and
   marked TODO-verify. As written it starts from the cluster Stage 2 run and trains on a JSONL that is not on the Hub,
   so the Modal `rl` function would refuse it (see "RL"). RL on Modal is also unverified.

## Files

| File | What it is |
| --- | --- |
| `scripts/modal/halo_pipeline.py` | The Modal app: `prepare`, `train_chain`, `rl` (+ `rl_rollout_server`), local entrypoints `run_prepare`, `run_train_chain`, `run_rl` |
| `src/cybercti/halo_rerun.py` | All the logic, without a Modal import: converter, manifest and data, estimates and cost guard, stage chain, prepare, CLI |
| `configs/modal/chain_final_a.yaml` | Final chain, branch A: stages, rerun and recipe configs, Hub and pending datasets, estimates, RL note. The app's default |
| `configs/modal/chain_final_b.yaml` | Final chain, branch B: A plus the knowledge continuation before SFT Stage 1 |
| `configs/modal/chain_final.yaml` | Superseded on Dec 10; kept for the record. It fails the link check |
| `configs/train/halo/rerun_v3_*.yaml` | Rerun cluster configs (6): the recipe configs with only dataset, start and output_dir changed |
| `scripts/scaleup_rerun_data_fixes.py`, `scripts/slurm/scaleup_rerun_data_fixes.sbatch` | The data fixes (post-cutoff ID filter, Stage 1 split) and Halo bakes of the fixed data |
| `tests/test_scaleup_rerun_data_fixes.py` | Filter and split tests |
| `configs/modal/chain_rehearsal.yaml` | The rehearsal chain (v3a data, rehearsal-only SFT configs) |
| `configs/train/halo/rehearsal_sft_stage{1,2}_v3a_full.yaml` | REHEARSAL-ONLY SFT stand-ins (R9 settings, 1 epoch); not the recipe |
| `scripts/slurm/modal_rehearsal_{env.sh,prepare.sbatch,chain.sbatch}` | The cluster rehearsal (Apptainer, Modal layout) |
| `scripts/modal/rehearsal_checks.py` | JSONL-against-Parquet bake comparison, reward rows |
| `scripts/modal/check_app_offline.py` | Imports the app with the Modal client and lists its functions, with the network cut |
| `tests/test_halo_rerun.py` | Converter, dataset link, cost guard and chain resume tests |

## Pins

| What | Pin |
| --- | --- |
| Trainer image | `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` (tag `hopper-1.3.0`). Its config labels (revision 14a6ce319, created 2026-12-01, version 1.3.0) equal the labels of the cluster SIF `$PROJECT_DIR/containers/halo_hopper-1.3.0.sif`. The moving tag `hopper`, which Halo's minimal Modal example uses, is now Halo 1.3.1 (digest `3defddf3...`, created Dec 9): never use it. |
| Rollout image | `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db` (tag `vllm-0.32.0-1.3.0`) |
| Halo code | The cluster binds the checkout `halo-private` at `9484e38a` (v1.3.0-112) over `/workspace`, so it trains with that code, not the image's 1.3.0 (`scripts/training/sft.py` and `grpo/online.py` differ). The Modal image does the same: the image's `/workspace` is moved to `/opt/halo-1.3.0-workspace` and the checkout is copied to `/workspace`. `run_*` refuses to start if the local checkout has changes under `halo/`, `scripts/` or `jinja-templates/`, or is not at `9484e38a` or a later commit that changes nothing there. The checkout moved to `24577140` on Dec 10; that commit only edits `competition/docs/SUBMISSION_CHECKLIST.md`, so it is accepted (before this change `run_*` would have refused it). |
| Model | `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Data | Each Parquet file at the Hub commit and with the sha256 of its manifest entry: mid-training `RISys-Lab/CyberCTI-Midtrain@9761d842` (`midtrain/v2/g30/`, 2 shards, 591,333 rows); SFT v3a and RLVR v2 on `RISys-Lab/CyberCTI-SFT@c46c367e` and `@fdd6fba6`; SFT Stage 2 v3 on `@befb4e31`. The final chains use the fixed data instead (see "Data fixes for the rerun") and Stage 2 v3c; six of its folders are not on the Hub yet. |
| Chat template | `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` (sha256 `a54ab784...`, equal to the cluster copy the configs name) |
| Our code | `src/cybercti`, `configs`, `data/manifests/datasets.yaml`, `scripts/stage5_rl_online.py`, `scripts/modal` and the eval catalogs (`data/raw/catalogs`, 169 MB, git-ignored) are copied into the image at `/opt/cybercti`. `run_*` refuses to start with uncommitted changes under `src`, `scripts`, `configs` or `data/manifests`, and records the git commit in each stage's plan. |

Halo's Hub loader (`org/name:config@split`) takes no revision, so a config never names a Hub dataset directly:
`prepare` downloads each file at its pinned commit to the volume and the converted config lists those local Parquet
files.

## Container layout (Modal and rehearsal)

| Path | Modal | Rehearsal |
| --- | --- | --- |
| `/cache` | volume `cybercti-hf-cache` (v2): `HF_HOME=/cache/hf`, data in `/cache/data/<repo>/<revision>/<path>` | `outputs/modal_rehearsal/cache` |
| `/runs` | volume `cybercti-runs` (v2): `/runs/<tag>/<run>/` (Halo `output_dir`), `/runs/<tag>/<run>.joblogs/` (resolved config, plan, train.log, done marker) | `outputs/modal_rehearsal/runs` |
| `/opt/cybercti` | copied into the image | read-only binds of this repo and the catalogs |
| `/workspace` | Halo checkout copied into the image | the checkout bound, as in every cluster run |

The datasets cache (tokenized and packed rows) is on the container disk (`/tmp/hf_datasets`), as the cluster keeps it
node-local, so each stage tokenizes again (a few minutes; see the timings).

## Config conversion (the recipe cannot drift)

`cybercti.halo_rerun.convert_config_text` copies the cluster config line by line and changes only the values of
`model_name_or_path`, `chat_template`, `output_dir`, `dataset`, `catalog_dir` and `tokenizer_path` (nested keys
included), by a fixed prefix map (`CLUSTER_PREFIX_MAP`). `validate_conversion` then checks that the two configs are
equal once those keys are dropped, that no `$PROJECT_DIR/` string is left and that every path is under `/cache`, `/runs`,
`/opt/cybercti` or `/workspace`. The `dataset:` list becomes the pinned Parquet files, in the order of the cluster
list (Halo concatenates in list order), after a link check: the cluster config's JSONL files must be exactly the files
the manifest notes name as the Parquet sources (the rehearsal also checked their sha256 prefixes). `max_steps` for a
smoke test and a W&B name suffix go on the trainer's command line, never into the config. An SFT config starts from
`<previous stage output_dir>/checkpoint-LAST`, which the chain resolves to the checkpoint recorded in the previous
stage's done marker (the highest `checkpoint-N` whose `trainer_state.json` says step N of N).

Checks added on Dec 10:

- **Recipe equality.** A chain stage may name a `recipe_config`. The stage's cluster config must then equal it once the
  path keys are dropped (`check_recipe`). The rerun configs `configs/train/halo/rerun_v3_*.yaml` are copies of the Dec
  10 recipe configs with only `dataset`, `model_name_or_path` and `output_dir` changed.
- **Stage graph.** The first stage starts outside `/runs`. Every later stage starts from a checkpoint of the previous
  stage's `output_dir`, and no two stages share one (`check_chain_graph`; `estimate`, `convert` and `link-check` print
  it). A named `checkpoint-N` must equal the previous stage's planned steps, and at run time the checkpoint in its done
  marker. The recipe configs name `checkpoint-5077`, which the filtered mid-training data no longer reaches (5,042
  steps), so the rerun configs use `checkpoint-LAST`.
- **Pending data.** A chain dataset may carry a `pending` block (folder and SHA256SUMS of JSONL built on the cluster,
  not on the Hub yet). Only the planning commands accept it, with `--allow-pending`. `prepare` and `chain` never do.
- **Source renames.** A chain dataset may carry `source_names`, for a source the cluster config lists under another
  basename with the same bytes. The final chains no longer use it: the v3 Stage 2 AnnoCTR Parquet was converted from
  `sft_stage2_cc/.../sft_train.jsonl` while the configs listed the same file (sha256 `b501c41febef`) as
  `sft_stage2_annoctr_cc_by_sa.jsonl`, but the v3c file is converted under its own basename. The sha256 prefix is still
  compared.

## Data fixes for the rerun (Dec 10, jobs 1894744 and 1897790)

CPU job 1894744 (prod, 16 CPUs, 96G, 9 min 42 s, no GPU, no API; `scripts/slurm/scaleup_rerun_data_fixes.sbatch` at
commit `82da560`) built all three fixes. Job 1897790 (same resources, 6 min 41 s, commit `7c2a7ed`, `STAGE1_ONLY=1`)
built the Stage 1 split again with chat rows kept to their first chunk (`sft_stage1_split_v2`, the one the chains
use; the first split `sft_stage1_split` stays on disk). Every input matched its SHA256SUMS first. Outputs are under
`$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/modal_final_v3/` (not in git), each folder with `report.json` and
`SHA256SUMS`. Nothing was deleted; the Halo datasets cache of the job stays in `bake/jobcache-1894744`.

**a) Post-cutoff ATT&CK IDs in mid-training.** The ID list and the matching rule are the Dec 10 benchmark audit's
(`outputs/benchmark_scaleup/audit/subject_inventory/context.json`, `post_technique_ids`: 39 technique and tactic IDs
created on or after 2025-07-01, such as T1685, T1680, T1686 and TA0112; sha256 `c71e151ccbed`). A row is dropped when
the ID pattern finds one of them in any string value of the row, as the audit counted. Kept lines are copied byte for
byte under the same shard names.

- v2d_g30: 591,333 rows in, 5,437 dropped (exactly the audit's count), 585,896 kept. By origin:
  mitre_attack_enterprise_stix 4,632, azure_sentinel 802, nvd 3. Most frequent IDs: T1685 2,509 rows, T1685.005 930,
  T1680 761, T1686 446. Every dropped row has the ID inside its messages, so the filter removes trained text, not
  metadata.
- Knowledge mix (branch B): 29,853 rows in, 60 dropped (50 ATT&CK, 10 Sentinel replay rows sampled from v2d_g30),
  29,793 kept.
- Counted, not removed (the SFT files are not mid-training): SFT Stage 1 v3 main 9 rows, Stage 2 v3 traces 40 rows,
  both AnnoCTR files 0 (`postcut_counts/`).

**b) SFT Stage 1 rows over 16,384 tokens.** Halo drops such rows at load; in v3 they were 1,383 general rows
(31.2M tokens, 14.5M reply tokens). Most are multi-turn, so they are split at turn boundaries
(`scripts/scaleup_rerun_data_fixes.py split`). Halo has no per-turn loss mask: completion-only masking trains every
model turn in a row. So a chunk never repeats an assistant turn. Chunk 1 is the conversation from its start. Each
later chunk is the leading system messages and the first user message (the task statement; for the terminal-agent
rows this holds the instructions and the first terminal output), then the next exchanges in order. An exchange starts
at a user message, so a tool result stays with its call. A later chunk therefore has two user turns in a row and does
not see the middle of the conversation. Lengths use the bake check's render (thinking-off template with the row's
`reasoning_effort`, gemma-4-26B-A4B-it tokenizer at `4d7ae49`). Rows at or under the limit are copied byte for byte,
and chunks keep every row key (id gets `#partKofN`).

That works for the terminal-agent rows: a later chunk is the task statement plus the current "New Terminal Output",
which is all the next command needs (read in the first split). It does not work for chat rows. Their first user
message is only the first question, and later user turns refer to replies the chunk cannot see ("That script looks
solid, thanks", "Could you extend the pipeline...", read in four `general_chat` chunks of the first split). Training
on those would teach answers to context that is not there. So in `sft_stage1_split_v2` the `general_chat` and
`general_conversational_agent` rows keep only their first chunk (`--first-chunk-only`).

- 1,383 rows over the limit became 2,664 rows: terminal agent 1,144 rows to 2,462 chunks, chat 201 rows to 201 first
  chunks, conversational agent 1 to 1. 38 rows could not be split and are dropped as before: the 37
  general_math_notool rows (one long prompt with a short reply; 153 reply tokens in all) and one terminal-agent row.
  28 terminal-agent exchanges with a single turn over the limit are left out (18,000 reply tokens), and 218 later chat
  chunks are left out (1,477,019 reply tokens).
- Reply tokens kept: terminal agent 10,480,376 of 10,498,376, chat 2,509,192 of 3,982,288, conversational agent
  5,841 of 9,764. In all 12,995,409 of the 14,490,581 that Halo dropped (89.7%).
- Halo bake of the new Stage 1 (main plus AnnoCTR, 302,484 rows; packed, bfd): 0 rows filtered for length (was 1,383),
  12,477 packed rows (was 10,576), 3,120 steps at 4 ranks (was 2,644), 201,708,159 tokens (was 170,737,003),
  78,266,252 trained tokens (was 65,149,211; 13,117,041 recovered, +20.1%). Longest document 16,384.
- The first split (every chat chunk kept) gave 12,566 packed rows, 3,142 steps and 79,746,103 trained tokens; it is
  not used.

**c) Stage 2 traces.** Since Dec 10 17:00 Stage 2 trains v3c, the v3 traces minus 880 main rows and 3 AnnoCTR rows that
name a held-out CVE (`docs/decisions.md`; `cti_traces_v3c-tok25/sft_train.jsonl`, 69,013 rows, and
`sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl`, 1,673 rows). The cluster Stage 2 configs already train it. Both
chains and the two rerun Stage 2 configs now point at v3c; its two datasets are pending (not on the Hub, specs
`sft_stage2_v3c` and `sft_stage2_v3c_annoctr_cc_by_sa`). The Stage 2 step count (1,798) is the v3 bake's; no v3c bake
exists (about 1.8% fewer trained tokens, so roughly 1,765 steps), and the guard only gets looser. v4
(`cti_traces_v4-tok25`, Baseten traces on v3c, 68,642 rows) exists since Dec 10 17:40 with `swap_report.json` and
SHA256SUMS; the push spec `sft_stage2_v4` is ready and dry-run staged. TODO after v4 is on the Hub: add rerun Stage 2
configs on v4 (with the v3c AnnoCTR file, which v4 does not change) and point both chains at it.

Other bakes in the same job: mid-training postcut 20,166 packed rows (5,042 steps, was 20,308 and 5,077); Halo still
drops 1,496 of its rows for length (rows over 16,384 tokens; the recipe run drops them as well; not fixed here). Knowledge mix postcut 424 packed rows, 106 steps, 24 rows dropped for length.

New files and sha256 (to be pushed as Parquet; the manifest notes must name these basenames and prefixes):

| Chain dataset (proposed Hub folder) | File | sha256 |
| --- | --- | --- |
| `midtrain/v2/g30_postcut` (585,896 rows) | `midtrain_v2d_g30_postcut/midtrain-00000.jsonl` | `298a21fd51549476c7c23673a38b07185a3d10b0cd355e60dbb01dc006cc4343` |
| | `midtrain-00001.jsonl` | `e76f771766af997b32eac00c4d4f92f5a35d368c7f17b39cd9a51f8767069803` |
| | `midtrain-00002.jsonl` | `d989445078abfc0f393b50557f380e86c58160049dc5d4403e78f577fe0efaac` |
| | `midtrain-00003.jsonl` | `c66ba84c1281672b3f46b3cf9235ec872cf041367e2ba98ee42c66883c16ab57` |
| | `midtrain-00004.jsonl` | `365adab2e8ba1d289dd5eb1d2798abcab7e0291028b05e51073c18905250e26b` |
| | `midtrain-00005.jsonl` | `4885587340d2bf265ade6268cb9d7b8780c36626104f64fb635f986b7c5146b8` |
| | `midtrain-00006.jsonl` | `a1d63994988167f3dc0a0471807f15c2480b229a4995c7d0ea91914191702f0b` |
| | `midtrain-00007.jsonl` | `c644082480950e1113bb4e2c14360c32d678e1b612462fa83f04edba6805a22e` |
| | `midtrain-00008.jsonl` | `3c67c0df97da68830d9a0e3b102be2cc119a5959bccd45486ab06f9d115e83a8` |
| | `midtrain-00009.jsonl` | `41002ecd72aa6ccbcbb4d1a5a947c6c9af60de2175df7cf466ca4d6abe75a5dd` |
| | `midtrain-00010.jsonl` | `ab7632b06355bd1aa7690a1a229e80307d5edaf21c47edd42f176e8af259ed7d` |
| | `midtrain-00011.jsonl` | `eebecb27dec22f880a1a13979a7a358204f29e36f8f89b109cb36f44b14f454c` |
| `midtrain/knowledge_v1/mix_postcut` (29,793 rows, B only) | `knowledge_mix_postcut/midtrain-00000.jsonl` | `a908c43b58e8975ca1ab42689b15f927ff32338ab5f2f6b551a22ba5bc5133d0` |
| `sft_stage1/v3/main_split` (299,459 rows) | `sft_stage1_split_v2/sft_stage1.jsonl` | `d71d46a9dac92c60c25b9e480ae76222ca1cba554e9e855d796de7aa16df424d` |
| `sft_stage1/v3/annoctr_cc_by_sa_off` (3,025 rows) | `outputs/scaleup/sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl` (existing file) | `be1180a1548457a1867666eccdc81ec85f6ea3c2d3a961448fd6e2de7b5cc950` |
| `sft_stage2/v3c/data` (69,013 rows) | `outputs/scaleup/sft_stage2/final/cti_traces_v3c-tok25/sft_train.jsonl` | `f462cec14b6645299fb86cc41508f53202a0f2ebe84096caef61699a1cc79cf5` |
| `sft_stage2/v3c/annoctr_cc_by_sa` (1,673 rows) | `outputs/scaleup/sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl` | `373899e7826917bef78e8e87a5e9bf54471904842d8ce7023c15b1fc20020780` |

The push specs check every row count above against the Parquet they convert, and check the filtered files against the
files they came from: each post-cutoff midtrain shard, the knowledge mix and both v3c files must be a drop-only subset
(same lines in the same order) of their source, and the Stage 1 split must name the Hub `sft_stage1_v3` file by sha256.

## Resume and the cost guard

- A stage whose `<run>.joblogs/stage_done.json` exists is skipped. A stage whose output folder or `.joblogs` exists
  without a done marker (a stopped run) is refused; nothing is deleted. Start a new `--tag`; cleaning up the stopped
  folder (`modal volume rm`) is the user's decision.
- Mid-training saves a full checkpoint every 1,000 steps (about 91 GB each, 6 in all with the final one, about 550 GB
  on the volume). These saves are model-only (`save_only_model: true`), so a stopped run cannot resume mid-stage; the
  stage starts over.
- A stopped stage is run again with `--set-aside-stopped`: the chain renames its two folders to
  `<name>.stopped-<time>` (a rename on the volume, nothing is deleted) and runs it from its start, after the finished
  stages are skipped. Without the flag the function refuses, as above.
- Preemption: Modal can preempt a GPU container and restart the function with the same arguments. With
  `--set-aside-stopped` the restart reruns only the interrupted stage; without it the restart stops at once and the
  call has to be repeated with the flag. Either way the paid time of the interrupted stage is lost. The 1.7.0 client accepts `nonpreemptible=True` on a function, but the
  client does not say whether Modal honors it for GPU functions or what it costs; the app leaves it unset. Check
  Modal's docs before the long run.
- Before each stage the function prints its plan: steps, saves, wall time, GPU-hours and USD. The stage runs in its
  own process group, and the guard stops the group once the stage has run 1.2 times its estimated wall time (exit
  124, `stage_failed.json`). When the trainer logs its real step count (`Total optimization steps`), the function
  prints the cost at that count.
- Estimates come from the chain file: seconds per step measured on the cluster (2.66 s mid-training, 2.80 s SFT, EP=4
  on 4 H200, 16,384-token packs), steps per epoch (packed rows / 4), startup and per-save minutes.
- Function timeouts: `prepare` 3 h, `train_chain` 24 h (Modal's maximum), `rl` 24 h. `run_train_chain` refuses a
  selection whose guard limits add up to more than 23.5 h; run the stages in two calls then (the first stage is
  skipped by its marker in the second).

## Setup (once)

All commands from the repo root on a `prod` node (the Modal client is Python, so not on the login node):

```bash
srun --account=$SLURM_ACCOUNT --partition=prod --cpus-per-task=4 --mem=8G --time=02:00:00 --pty bash
source $PROJECT_DIR/workspace/CyberCTI/.venv-modal/bin/activate     # modal 1.7.0, pyyaml (Python 3.12)
modal token new          # prints a URL; open it in a browser logged in to the Modal account
# Secrets by name; the values never go into a file in the repo. Either use the dashboard
# (modal.com/secrets: "cybercti-hf" with HF_TOKEN, "cybercti-wandb" with WANDB_API_KEY), or from this shell:
set +x; set -a; source .env >/dev/null 2>&1; set +a
modal secret create cybercti-hf HF_TOKEN="$HF_TOKEN"
modal secret create cybercti-wandb WANDB_API_KEY="$WANDB_API_KEY"
unset HF_TOKEN WANDB_API_KEY
```

The HF token needs read access to the private `RISys-Lab` dataset repos. The volumes are created on first use.

## Commands, in order

```bash
# 0. Plan without Modal (no network): stage graph, conversions, link checks, estimates. Until the pending data is on
#    the Hub, add --allow-pending (planning only); link-check --verify-sha also hashes the cluster JSONL files.
python -m cybercti.halo_rerun estimate --chain configs/modal/chain_final_a.yaml --repo . --tag final
python -m cybercti.halo_rerun estimate --chain configs/modal/chain_final_b.yaml --repo . --tag final
# 1. Download the model and data to the volume, sha256-checked (CPU only). B adds the knowledge mix.
modal run scripts/modal/halo_pipeline.py::run_prepare --chain configs/modal/chain_final_b.yaml
# 2. Paid smoke test (below), then 3. the final chains, detached so that closing the shell does not stop them.
#    Same --tag for both: B finds A's mid-training done marker and skips that stage.
modal run --detach scripts/modal/halo_pipeline.py::run_train_chain --chain configs/modal/chain_final_a.yaml --tag final \
  --set-aside-stopped
modal run --detach scripts/modal/halo_pipeline.py::run_train_chain --chain configs/modal/chain_final_b.yaml --tag final \
  --set-aside-stopped
# Watch and inspect:
modal app logs cybercti-halo-rerun
modal volume ls cybercti-runs /final
modal volume get cybercti-runs /final/<run>.joblogs/stage_done.json .
```

Use `PYTHONPATH=src` for step 0 (or install nothing: the module needs only PyYAML). Without `--detach`, `modal run`
stops the app when the local client exits. Start chain B only after A's mid-training has its done marker: while A is
still in mid-training, B finds the folder without a marker and refuses (and `--set-aside-stopped` would move A's
running folder aside). RL starts from the last stage of the chain it is given (`--chain`); docs/decisions.md (Dec 10)
puts RL on the line A Stage 2 checkpoint.

## Estimates (Modal, H200:4, 16 physical cores, 192 GiB)

Prices from `docs/stages/05_training.md` (read Dec 5): $4.99 per H200-hour, $0.0000131 per core-second, $0.00000222 per
GiB-second; no region pin (a pin costs 1.15 to 1.75 times). CPU and memory add $0.75 and $1.53 per hour.

**H200-hours from the cluster runs.** Mid-training job 1893317 (recipe config and data; `sacct`: COMPLETED,
11:46:37 to 15:34:45, 3:48:08 on 4 H200, 16 CPUs, 192G, so 15.21 H200-hours). Its progress bar ended at 5,077 steps
in 3:44:41, 2.66 s per step with its 6 saves included. SFT: 2.80 s per step (R9 job 1854361). Steps: packed rows / 4
ranks from Halo `prepare_dataset.py` bakes; the recipe data from the v3 bake check (jobs 1894295 and 1894294), the
fixed data from jobs 1894744 and 1897790.

| Stage | Steps, recipe data | Steps, fixed data | H200-hours at cluster speed, fixed data |
| --- | --- | --- | --- |
| Mid-training (1 epoch) | 5,077 (15.21 H200-hours measured) | 5,042 | 15.1 (3.78 h) |
| Knowledge continuation (B) | about 90 (estimate) | 106 | 0.6 (0.14 h) |
| SFT Stage 1 | 2,644 | 3,120 | 9.7 (2.43 h) |
| SFT Stage 2 | 1,798 | 1,798 (unchanged) | 5.6 (1.40 h) |
| Chain A | | | 30.4 |
| Chain B | | | 31.0 |

**Modal estimates.** `python -m cybercti.halo_rerun estimate --allow-pending` on Dec 10 (chain files at this commit).
8 minutes of startup and 3 minutes per 91 GB save are added (15 and 6 for the short knowledge continuation, whose
guard margin would otherwise be about 3 minutes), which is why they are above the cluster column:

| Stage | Steps | Wall | GPU-hours | GPU $ | CPU + memory $ | Total $ | Guard stops at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prepare (CPU, 8 cores, 32 GiB; no GPU) | | about 10 min (8 min on the cluster) | 0 | 0 | about 0.1 | about 0.1 | 3 h timeout |
| mid-training (1 epoch, postcut) | 5,042 | 4.16 h | 16.64 | 83.01 | 9.52 | 92.53 | 4.99 h |
| knowledge continuation (B only) | 106 | 0.43 h | 1.71 | 8.55 | 0.98 | 9.53 | 0.51 h |
| SFT Stage 1 (split v2) | 3,120 | 2.61 h | 10.44 | 52.10 | 5.97 | 58.07 | 3.13 h |
| SFT Stage 2 (v3c; steps from the v3 bake) | 1,798 | 1.58 h | 6.33 | 31.57 | 3.62 | 35.19 | 1.90 h |
| **Chain A** | | 8.35 h | 33.40 | 166.68 | 19.11 | 185.79 | 10.02 h |
| **Chain B** | | 8.78 h | 35.12 | 175.23 | 20.09 | 195.32 | 10.53 h |
| B after A, same tag (mid-training skipped) | | 4.62 h | 18.48 | 92.22 | 10.57 | 102.79 | 5.54 h |
| **A and B** | | 12.97 h | 51.88 | 258.90 | 29.68 | 288.58 | 15.56 h |

RL is not in these numbers (see "RL": roughly 45 H200-hours, about $225, once it can run). Stage 1 grows by 476
steps (18%) because the split rows now train; that adds about $8 against the recipe data. Both chains stay under the 23.5 h limit of one `train_chain`
call. The guard column is the most a stage can cost before it is stopped (1.2 times its total). Saving a checkpoint on the volume is assumed to take 3 minutes and
loading the model and data 8 minutes (34 s and 1.4 to 2.3 min on /dpc in the rehearsal); the smoke test measures
both on Modal. Volume storage (about 750 GB with the six mid-training checkpoints) is billed separately by Modal.
The image pull and build run before the function starts and are not in these numbers.

## Rehearsal on the cluster (Dec 10)

Same pinned image (the cluster SIF `halo_hopper-1.3.0.sif`) under Apptainer, in the Modal layout (`/cache`, `/runs`,
`/opt/cybercti`, `/workspace`), with the cache and runs under `outputs/modal_rehearsal/` (231 GB now: the 52 GB model,
0.9 GB data and two 91 GB checkpoints; nothing deleted). The trainer ran offline from the cache.

| Job | What | Result | Time |
| --- | --- | --- | --- |
| 1894138 (prod, 16 CPUs) | link check, `prepare`, bake comparison, reward rows | link check: the 15 cluster JSONL files are exactly the manifest's Parquet sources, sha256 prefixes match. `prepare`: model at `4d7ae498` (51.6 GB weights) and the 7 Parquet files at their pinned commits, every sha256 matching the manifest. Bake comparison FAILED for two reasons, see below. Reward rows PASS | 11 min (prepare 8 min: model 442 s, data 2 to 8 s per file) |
| 1894163 (prod) | the CPU checks again after the two fixes | PASS for all: bake comparison of mid-training, SFT Stage 1 and Stage 2; reward rows | 4 min |
| 1894143 (gpu, 4 H200) | `cybercti.halo_rerun chain --stages midtrain,sft_stage1 --max-steps 10` | COMPLETED; both done markers written | 6 min 43 s |

What each check showed:

- **Hub Parquet data.** The first 48 rows of each Parquet file equal the first 48 rows of the cluster JSONL it was
  converted from, and Halo's own preparation script (`prepare_dataset.py`, with the converted config's template
  settings) gives identical `input_ids` and `labels` for both. In training, mid-training reported 20,308 packed rows
  (as the cluster run 1893317) and SFT Stage 1 v3a 10,587.
- **Chat template and completion-only masking.** In row 0 of each stage exactly one span is trained, from the
  model-turn opener `<|turn>model\n` through the closing `<turn|>`; the system and user turns are masked. Mid-training
  and SFT Stage 1 render the thinking-off channel (`<|channel>thought\n<channel|>` before the answer). SFT Stage 2
  renders the thinking trace. The first run (1894138) failed this check for two reasons. My pass rule wrongly
  expected `<|turn>model\n` to be masked; Halo trains it, as the Stage 5 render checks had already found, so the rule
  now checks the trained span. And the rehearsal Stage 2 config failed outright: Halo refuses `reasoning_effort_field:
  reasoning_effort` because the Stage 2 v3a rows have no such column. The stand-in now uses Halo's
  `gemma4-reasoning-effort.jinja` without that field, as the R2 and R5 configs did. **The frozen Stage 2 config needs the
  same choice.**
- **Checkpoints and the stage handoff.** Mid-training started from the cached model, ran 10 steps (first step 29 s
  with compilation, then 2.85 s per step), saved `checkpoint-10` (91 GB, about 34 s) and wrote its done marker.
  SFT Stage 1's resolved config has `model_name_or_path: /runs/reh1210/scaleup_midtrain_v2d_g30_full_wb/checkpoint-10`;
  it loaded that checkpoint, trained 10 steps (3.08 s per step; loss 0.65 to 0.72, against 2.38 to 1.28 for the
  first mid-training steps) and saved its own `checkpoint-10`.
- **Stage timings** (start of the stage to its done marker): mid-training 233 s (2 min 19 s to the first step:
  model load, then tokenizing and packing 591,333 rows on 24 processes); SFT Stage 1 163 s (1 min 26 s to the first
  step).
- **Cost guard and W&B.** Each stage printed its plan ($4.25 for 10 steps, guard at 0.23 h) and the trainer's step
  count, and finished well inside the guard. W&B runs `scaleup_midtrain_v2d_g30_wb-modal-rehearsal-reh1210` and
  `rehearsal_sft_stage1_v3a-modal-rehearsal-reh1210` were created online.
- **RL reward.** In the trainer image with our package copied in, `cybercti.rl_reward` imports, and the full grader
  (`CyberCTIGrader`) scores one RLVR v2 row of each kind on reference replies: `cti` (t04), `boxed_exact`,
  `mcq_letter` all 1.0; `ifeval` 0.0 on a reply that ignores its instructions, as expected. No RL training was run.
- **Modal app, offline.** In `.venv-modal` (modal 1.7.0) with the network cut, the app imports and its four
  functions have the planned GPU, CPU, memory, volumes, secrets and timeouts; the entrypoints take only scalar
  flags, including every flag used on this page.

The rehearsal did not test the Modal-only parts: the image build (the copy of the Halo checkout over `/workspace`),
volume speed, `modal.Volume.commit` of 91 GB checkpoints, secrets and preemption.

## Smallest paid smoke test

After the setup above, `run_prepare` first (CPU only, about $0.1, needed by every later run):

```bash
modal run scripts/modal/halo_pipeline.py::run_prepare --chain configs/modal/chain_rehearsal.yaml
modal run scripts/modal/halo_pipeline.py::run_train_chain --chain configs/modal/chain_rehearsal.yaml \
  --tag smoke1 --stages midtrain,sft_stage1 --max-steps 2 --run-name-suffix modal-smoke
```

This runs the rehearsal on Modal: the real mid-training config for 2 steps, then the SFT Stage 1 stand-in for 2 steps
from its checkpoint, in one `train_chain` call on H200:4. It checks what the cluster could not: the image build, the
`/workspace` overlay, the secrets, the volumes, a 91 GB save and `commit`, and the handoff between stages on Modal.
Estimated cost: $4.11 per stage by the planner ($8.22 in all, guard at 0.22 h per stage, so at most about $10), plus
the image build. At the speeds measured on the cluster it would be about $1.50 per stage. Use the rehearsal chain,
not the final one: it runs today (the final SFT configs do not exist) and its v3a data is in the manifest. Read
`/runs/smoke1/<run>.joblogs/train.log` with `modal volume get` for the time to step 1 and the save time, and put them
into `startup_min` and `save_min` before the long run. A midtrain-only smoke test (`--stages midtrain`) costs about
$4.10 but does not test the handoff. After the smoke test, the two 91 GB checkpoints stay on the volume until the
user removes them.

## RL

`rl` is UNVERIFIED and refuses to run without `--confirm-unverified`. Halo documents no Modal recipe for online GRPO
(`human-docs/modal.md`, "Online and environmental GRPO"): the trainer and the vLLM rollout server are separate images,
and a Modal function has one image, so an `H200:8` single container cannot hold both. The app therefore runs the
trainer (`rl`, H200:4, EP=4) and `rl_rollout_server` (Halo vLLM image with the Modal client installed, H200:2, TP=2,
the flags of `stage5_rl_train_tp2.sbatch`) as two containers on Modal's IPv6 container network (`i6pn=True`), meeting
through a `modal.Dict`. Untested points: whether i6pn reaches the server's port and NCCL weight-sync port, IPv6
literals in Halo's `vllm_server_host`, NCCL over TCP without RDMA between two machines (each weight sync moves about
52 GB), and the RL config itself. The scale-up RL config is `configs/train/halo/scaleup_rl_v3_grpo.yaml` (plain
GRPO on the line A Stage 2 checkpoint, docs/decisions.md Dec 10), named in the `rl` block of both chain files and
marked TODO-verify. It reached `scaleup-v2` in `f522374` after this branch forked, and was read there (16:30) but
not checked by the tools. As written it cannot run in the Modal `rl` function:

- it starts from `.../compare/scaleup_sft_stage2_v3_full/checkpoint-LAST` (the cluster Stage 2), while the `rl`
  function requires the last stage of the chain given (`rerun_v3_sft_stage2_full` for A);
- its data, `outputs/scaleup/rl_v3/train/train_items.jsonl` (3,200 rows), is not on the Hub, and the `rl` function
  hard-codes the dataset `rlvr_v2`, so the link check fails;
- its items are chosen by a hardness prescreen on the cluster Stage 2 checkpoint, so for a model trained on Modal the
  prescreen and selection would have to run again on that model (or the cluster selection be reused, by decision);
- it is laid out for 5 GPUs (trainer EP=4, one TP=1 rollout server); the Modal app uses a 4-GPU trainer and a
  separate 2-GPU server.

Its own estimate is about 7.5 h for 100 steps on 5 H200. In the Modal layout (6 H200) that is roughly 45 H200-hours,
about $225 plus CPU and memory, not counted in the chain totals. `stage5_rl_r9.yaml` names an old dataset and fails the
link check against `rlvr_v2`. The cluster check covered only the reward: in the trainer image
with our package, `cybercti.rl_reward` imports and the full grader scores one RLVR v2 row of each kind (results
above). For the paid RL run, HF Jobs is the documented route (below).

## RL checkpoint eval on Modal (backup for the cluster eval)

Measured Dec 12 on GRPO checkpoint-50 of RL v5 (run `su_v5_rl_ck50_modal`). The Modal app
`scripts/modal/eval_pipeline.py` runs the GPU part of `stage5_eval_checkpoint.sbatch` (KIND=full) on one H200 with the
cluster's frozen vLLM 0.32.0 and client packages. `scripts/slurm/modal_eval_ckpt.sbatch` is a CPU job on prod that
uploads the checkpoint if the volume lacks it, waits on the Modal run, downloads the eval folder and runs
`eval_inputs.sh finish`. The report then lands in the usual place,
`CyberCTI-stage4/outputs/stage5/eval/<RUN_NAME>/report.md`. Modal auth comes from `.env`. Never run the Modal client on
the login node.

Already on the volume `cybercti-runs` under tag `rl_v5`: the staged dev,general inputs
(`/rl_v5/eval_inputs/dev_general`, 2,762 dev items in 19 tasks and 500 general, the same as the cluster v5 evals), the
final-part inputs (`/rl_v5/eval_inputs/final`, seed 42, the same as the v5.1 staging) and GRPO checkpoint-50. The
base tokenizer is in `cybercti-hf-cache`. The local staged folders are
`outputs/coordinator/modal_rl_v5/eval_inputs/{dev_general,final}`. Their benchmark lists name these absolute paths,
so keep the folders.

Trigger the dev,general eval of a finished checkpoint. Wait until the checkpoint has all its files (31 weight shards,
the index and trainer_state.json) and nothing has written to it for 5 minutes. A partial upload is refused, but
the sbatch cannot repair one.

```bash
cd $PROJECT_DIR/workspace/CyberCTI
R=$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/rl_v5/runs
CK=$R/scaleup_rl_v5_grpo/checkpoint-100 RUN_NAME=su_v5_rl_ck100_modal REF=su_v5_ep2_dev \
  sbatch scripts/slurm/modal_eval_ckpt.sbatch
CK=$R/scaleup_rl_v5_sdpg/checkpoint-100 RUN_NAME=su_v5_sdpg_ck100_modal REF=su_v5_ep2_dev \
  sbatch scripts/slurm/modal_eval_ckpt.sbatch
# Public (final) part, seed 42. Not run on Modal yet; the cluster gives this part 160G, the app 128 GiB.
CK=$R/scaleup_rl_v5_grpo/checkpoint-100 RUN_NAME=su_v5_rl_ck100_final_modal PARTS=final SEEDS=42 \
  STAGE_DIR=$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/modal_rl_v5/eval_inputs/final \
  sbatch scripts/slurm/modal_eval_ckpt.sbatch
```

Log: `slurm_logs/modal-eval-ckpt-<job>.out`. Downloads go to `outputs/coordinator/modal_rl_v5/eval_results/`. The
`_modal` suffix keeps the run apart from the cluster run of the same checkpoint. The app refuses to start if `src`,
`configs` or `scripts/modal` have uncommitted changes, and it refuses an existing output folder, so a failed run needs
a new RUN_NAME. Watch with `modal app list` and stop with `modal app stop <app id>`, both inside srun on prod. Several
checkpoints can run at once: each is its own H200 container.

Steps, times and cost (Modal rates read with `modal billing rates` on Dec 12: H200 4.99 USD per hour, CPU 0.0473 USD
per core-hour, memory 0.008 USD per GiB-hour, so 6.20 USD per hour for the app's 4 cores and 128 GiB):

| Step | Time | Cost |
| --- | --- | --- |
| Stage inputs (`eval_inputs.sh stage`, once per tag and part; done for `rl_v5`) | about 1 min | none |
| Upload the inputs (31 MB) | 14 s | none |
| Upload one checkpoint (97.3 GB, 41 files) | 966 s, about 100 MB/s or 6.0 GB/min (the Stage 1 checkpoint on Dec 11: 996 s) | none |
| Modal run, dev 3 seeds + general seed 42 | 2,827 s (server ready at 254 s, dev done at 2,560 s, general at 2,824 s) | about 4.90 USD (seconds times the rates; the two smokes matched the billing report to the cent) |
| Download the eval folder | 9 s | none |
| `eval_inputs.sh finish` (prepare with the local checkpoint, item check, report) | about 1 min | none |
| **One eval from trigger, checkpoint not yet uploaded** | **about 66 min** (the cluster dev eval takes 43 to 50 min once it starts) | **about 5 USD** |

The cap-5 smoke (95 dev items x 3 seeds, 25 general) took 812 to 835 s and cost about 1.40 USD. Most of it is
server start and the long tail of 16,384-token replies. The app's 3 h timeout bounds a hung run at about 18.60 USD.
Volume storage of the checkpoints is billed on top; at 91 GB each it adds up, so ask the user before uploading many.

Check against the cluster run of the same checkpoint, once both reports exist. `report` overwrites `report.md` and
`report.json` in the run folder, so run it on a copy:

```bash
srun -p prod -A "$SLURM_ACCOUNT" -c 2 --mem 16G -t 20 bash -c '
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
P=$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/modal_rl_v5/parity
cd $PROJECT_DIR/workspace/CyberCTI && mkdir -p $P && cp -r $E/su_v5_rl_ck50_modal $P/ck50_modal_vs_cluster
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage5_eval_checkpoint.py report \
  --run $P/ck50_modal_vs_cluster --ref $E/su_v5_rl_ck50'
```

Result for GRPO checkpoint-50 (Modal `su_v5_rl_ck50_modal` against cluster `su_v5_rl_ck50`, job 1946622, same
items, seeds 42,43,44 on dev and 42 on general, temperature 1.0, same vLLM non-default args apart from the paths):

| Part | Modal | Cluster | Paired delta (2 SE) | Parse failures, Modal / cluster |
| --- | ---: | ---: | ---: | ---: |
| CTI dev, mean of 19 tasks | 55.74 | 56.78 | -1.04 (1.31) | 0.22% / 0.17% |
| General, mean of 5 tasks | 88.33 | 89.53 | -1.20 (1.44) | 0.60% / 0.80% |

One of 19 dev tasks is flagged: t02, 17 items, -11.0 (2 SE 10.1). One flag in 19 tasks is about what noise gives at
the 2 SE level. The mean over all 8,286 dev rows differs less, 72.76 vs 72.98 (-0.22); the task-mean gap comes mostly from the small tasks (8 to 26 items), and t02 alone accounts for about -0.58 of it. Two Modal smokes with the same seed on the same platform also differed (dev 53.9 vs 53.3, general 23 vs 24 of 25), so a seed does not reproduce a run and the paired SE is the yardstick. Every parse failure on both platforms is a reply truncated at 16,384 tokens. Against the
v5 reference (`su_v5_ep2_dev`), the Modal run gives CTI +0.20 (2 SE 1.89) and the cluster run +1.24 (1.94), both within 2 SE.
The two Modal-vs-cluster deltas are within 2 SE but both negative, so a platform shift of about 1 point cannot be ruled out from one pair.
When a decision turns on a gap of about 1 point, compare runs from the same platform.

## HF Jobs fallback (written from Halo's docs, not run)

Halo documents HF Jobs (`human-docs/huggingface-jobs.md`): the same pinned image, private Storage Buckets mounted with
`-v hf://buckets/...`, and local folders mounted with `-v ./dir:/path:ro` (`hf jobs run` uploads the folder to a bucket
and mounts it read-only). Prices: $20 per hour for `h200x4`, $40 for `h200x8`, billed per minute while starting or
running. **The default job timeout is 30 minutes: always pass `--timeout`.** Mid-training needs `--timeout 6h` (guard
estimate 5.1 h); a job that hits its timeout is killed with no final checkpoint.

The same container layout as on Modal makes `cybercti.halo_rerun` work unchanged: buckets at `/cache` and `/runs`, our
code at `/opt/cybercti`, and the Halo checkout at `/workspace` (exported without `.git`, 69 MB), so that the job trains
with the cluster's Halo code and not the image's 1.3.0. Running `cybercti.halo_rerun chain` instead of `torchrun`
directly keeps the stage resume, the sha256 check and the cost guard.

```bash
hf buckets create cybercti-cache --private
hf buckets create cybercti-runs --private
mkdir -p /tmp/hfjobs_ctx && git -C $PROJECT_DIR/workspace/halo-competition/halo-private archive --format=tar --prefix=halo/ 9484e38a | tar -x -C /tmp/hfjobs_ctx
MOUNTS="-v hf://buckets/<org>/cybercti-cache:/cache -v hf://buckets/<org>/cybercti-runs:/runs \
  -v /tmp/hfjobs_ctx/halo:/workspace:ro -v ./src:/opt/cybercti/src:ro -v ./configs:/opt/cybercti/configs:ro \
  -v ./data/manifests:/opt/cybercti/data/manifests:ro"
ENVS="-e PYTHONPATH=/workspace:/opt/cybercti/src -e CYBERCTI_REPO=/opt/cybercti -e HF_HOME=/cache/hf \
  -e HF_DATASETS_CACHE=/tmp/hf_datasets -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e WANDB_MODE=online"
IMG=public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
# 1. Model and data into the cache bucket on a CPU flavor (`hf jobs hardware` lists them; cpu-upgrade is an example).
hf jobs run --detach --name cybercti-prepare --flavor cpu-upgrade --timeout 3h --secrets HF_TOKEN $MOUNTS $ENVS $IMG -- \
  python -m cybercti.halo_rerun prepare --chain /opt/cybercti/configs/modal/chain_final_a.yaml
# 2. One stage per job, each with its own timeout; a finished stage is skipped by its done marker.
hf jobs run --detach --name cybercti-midtrain --flavor h200x4 --timeout 6h --secrets HF_TOKEN --secrets WANDB_API_KEY \
  $MOUNTS $ENVS $IMG -- \
  bash -c 'cd /workspace && HF_HUB_OFFLINE=1 python -m cybercti.halo_rerun chain \
    --chain /opt/cybercti/configs/modal/chain_final_a.yaml --tag final --stages midtrain'
```

Untested points: write speed of a bucket mount for 91 GB checkpoints, whether the read-only `/workspace` mount is
enough for Halo (it writes only under `output_dir` and `TMPDIR` on the cluster), and whether `cpu-upgrade` has the
disk for the 52 GB model on its way into the bucket. Online GRPO on HF Jobs runs the vLLM server and the trainer as
two jobs in one network group, Halo's documented recipe.

## Problems found

1. **Blocking: fixed data not on the Hub.** Six folders of the final chains have no manifest entry (see the status
   at the top and the sha256 table in "Data fixes for the rerun"). The specs in `scripts/scaleup_push_hub.py` exist and
   a dry run staged them; the push needs the user's approval. After the push, remove the `pending` blocks from the
   chains, and update `tests/test_halo_rerun.py` (`test_final_chains_stage2_trains_v3c_pending` and the pending plan
   test expect pending Stage 2 data).
2. **Resolved Dec 10: SFT configs and v3 manifest.** The recipe SFT configs exist and the v3 Parquet configs are in
   the manifest. Planning the recipe chain (`chain_final.yaml`) then failed on two links: the Stage 1 configs train the
   AnnoCTR thinking-off copy (`be1180a1548e`), which is not on the Hub (the Hub has `ab3876008965` without
   `reasoning_effort`), and the Stage 2 AnnoCTR Parquet names its source by the original basename `sft_train.jsonl`.
   The final chains handle the first as pending data and, until Dec 10 17:00, the second with `source_names`; they now
   train v3c, whose AnnoCTR file is converted under its own name.
3. **Resolved Dec 10: fixed checkpoint in the recipe configs.** `scaleup_sft_stage1_v3_full.yaml` and
   `scaleup_midtrain_v2d_g30_kanneal.yaml` start from `.../checkpoint-5077`. The filtered mid-training data has 5,042
   steps, so that checkpoint would not exist and the paid chain would stop at Stage 1. The rerun configs use
   `checkpoint-LAST`, and the stage graph check refuses a named checkpoint that differs from the planned steps.
4. **Halo code is not the image's.** The cluster trains with the `halo-private` checkout (`9484e38a`, now
   `24577140` with a docs-only commit), 112 commits past the image's 1.3.0. The Modal image copies that checkout over
   `/workspace`. `run_*` refuses a checkout with changes under the trained paths. This overlay is the main untested
   part of the image.
5. **The moving `hopper` tag is now Halo 1.3.1.** Halo's minimal Modal example uses it. The app pins the 1.3.0
   digest.
6. **RL on Modal is unverified** (see "RL"). The HF Jobs network group is the documented route.
7. **Preemption and resume.** Checkpoints are model-only, so an interrupted stage starts over from its start, and up
   to one stage of paid time is lost (mid-training: up to $94). `--set-aside-stopped` limits the loss to that one
   stage.
8. **Storage.** Mid-training keeps six 91 GB checkpoints (every 1,000 steps plus the final one), about 550 GB on the
   volume, and only the last one is used. This is in the frozen config, so the chain keeps it.
9. **Disk not set.** The tokenized datasets cache is on the container disk (`/tmp`); the app sets no
   `ephemeral_disk`, so the default has to hold the packed mid-training data (a few GB). It was not measured on Modal.
10. **Rehearsal leftovers.** `outputs/modal_rehearsal/` holds 231 GB (the model, the data and two 91 GB rehearsal
    checkpoints). Removing it is the user's call.
11. **Cleanup in sbatch traps.** The rehearsal sbatch files remove their node-local temp folder (`$JOBCACHE` under
    `$SLURM_TMPDIR`) on exit with `rm -rf`, as `stage5_compare_train.sbatch` does. Nothing else is deleted.
    `scaleup_rerun_data_fixes.sbatch` deletes nothing.
12. **Split chunks lose the middle of a conversation.** A later terminal-agent chunk sees the task statement and the
    current terminal output, not the turns between, and its reply's `analysis` field may refer to earlier output. Chat
    rows keep only their first chunk for this reason (1.48M reply tokens left out). Filtering everything would lose
    14.5M reply tokens; repeating earlier turns as context would train them twice, since Halo has no per-turn mask.
13. **Mid-training still drops 1,496 rows for length** (Halo, at load). Each is over 16,384 tokens, so at least 24.5M
    tokens. The recipe run drops them too; not fixed here.
14. **Post-cutoff IDs left in SFT.** 9 Stage 1 rows and 40 Stage 2 rows name one of the 39 IDs (counted, not
    removed). SFT runs after the filtered mid-training, so whether to drop them is the coordinator's call.
15. **Filter scope.** The filter covers technique and tactic IDs only, as the audit's count did. Groups, software and
    campaigns created after the cutoff (G, S, C IDs) are not filtered.
16. **Loosened guard on the paid path.** `run_*` now accepts a Halo checkout past `9484e38a` when nothing under
    `halo/`, `scripts/` or `jinja-templates/` changed. Before, it would have refused the current checkout `24577140`.
17. **W&B run names.** The rerun configs keep the recipe `run_name` (a non-path key, held equal to the recipe), so
    Modal runs share names with the cluster runs. Tell them apart by the run's creation time or config path.
18. **Fixed-data outputs.** `outputs/scaleup/modal_final_v3/` holds about 15 GB (12 GB of it Halo bakes and the jobs'
    datasets cache in `bake/`). Removing the bakes is the user's call.
