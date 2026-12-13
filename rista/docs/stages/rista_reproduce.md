# Reproducing RISTA (recipe R9), the model of the initial PoC submission

Written Dec 8, 2026. Every path, hash, job id and command below was checked against the files, Slurm
accounting or the agents' session logs on that day. Where a value is reconstructed and not recorded, the text
says so.

## 1. What RISTA is

RISTA is the run `r9_midsft_v2tok25label_ep2_full/checkpoint-894`: Gemma 4 26B-A4B-it after two full fine-tunes.

1. Mid-training (run `r3_midtrain_full`, recipe R3 stage 1): one epoch over the chat-wrapped mid-training corpus
   v1-chat (169,078 rows of Gemma's own rewrites of ATT&CK, CWE, CAPEC, NVD, Atomic Red Team, Sentinel and Splunk
   records, thinking off).
2. SFT (run `r9_midsft_v2tok25label_ep2_full`, recipe R9): two epochs from the mid-training checkpoint over
   `r9_data/sft_train.jsonl`, which is all 15,871 rows of `v2-tok25` (thinking on) plus 9,013 thinking-off label rows
   (7,324 t14 gold mitigation rows and 1,689 ATT&CK catalog mitigation rows).

The recipe record is `outputs/stage5/compare/recipes.md` (kept on branch `stage5-outputs-archive` and local disk; `outputs/` is not tracked on this branch), sections "R3" and "R9 and R8". The report
calls R9 "RISTA (final)" in its Table D0. The RL checkpoints (RL ck40, ck60) start from RISTA but are not RISTA.

## 2. Inputs

### 2.1 Base model

`google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, local snapshot
`$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

### 2.2 Training data, as trained

Both files were local only until Dec 8. They are now in the private Hub dataset repos. Use these copies.

Mid-training corpus v1-chat: Hub `RISys-Lab/CyberCTI-Midtrain`, revision
`fab30cab040c8b2601ab4b8408af2bc45b3d789f`, folder `corpus/v1-chat/`. Local folder
`$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/corpus/v1-chat/`.

| File | Rows | Bytes | sha256 |
|---|---|---|---|
| `corpus-00000.jsonl` | 50,000 | 97,183,405 | `2c7b1399f3751f69224ee739a2d86b38bd7c0ed514173a2a2724757c49384496` |
| `corpus-00001.jsonl` | 50,000 | 78,722,326 | `ab5a5bd7350319c6d9aa7cac2273f709a196f86fce24560090dacc69d731410d` |
| `corpus-00002.jsonl` | 50,000 | 70,738,910 | `a544dda22b2a4b2aba6ab2c8b514155be6129a8ec48d0d4fd1b8d332a9f809f0` |
| `corpus-00003.jsonl` | 19,078 | 33,716,521 | `48e3b576290834fb1c89807103e25b8cbe865aa188d0d191fc05a8569b709f86` |
| `SHA256SUMS` | | 340 | `dd6e6f6b24156631ba974947e1db948a084e212b2d7ec501069f1eefb6aa69fd` |
| `chat_report.json` | | 6,109 | `120324483a4c75a02ee87808fe6e1a8f9698d19190027fdbcfbbd466bf25e85f` |

The R3 run recorded the sha256 of `SHA256SUMS` (`sha256sums:dd6e6f6b...` in its `run_meta.json`), and the four
shards match `SHA256SUMS`. `chat_report.json` had no recorded hash before Dec 8; the value above was computed then.

R9 SFT file: Hub `RISys-Lab/CyberCTI-SFT`, revision `4600be7df63be1c931f6ee7ad73e518de4c90e80`, folder `sft/rista-r9/`. Local folder
`$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/r9_data/`.

| File | Rows | Bytes | sha256 |
|---|---|---|---|
| `sft_train.jsonl` | 24,884 | 105,264,249 | `9cb3eea1f5465acbbe15b539edc77fa38d0f3498dc74acac2101d4edf0e3bffd` |
| `report.json` | | 2,463 | `7e431b9a46a71d7f3ce6efa29f0d6a42c6887182e79255e2c2fb3920e434ea59` |
| `SHA256SUMS` | | 82 | `e0ebcf135ef3b9a3243f44edd3a4969d560cc1fcbcd9f5358157499e3903bfea` |

The sha256 of `sft_train.jsonl` is the one in recipes.md, in `report.json` and in the R9 `run_meta.json`. The
other two files had no recorded hash before Dec 8.

Checks on Dec 8 (job 1876209, `prod`): `sha256sum -c SHA256SUMS` passed in both folders and `wc -l` gave the row
counts above. Before the upload both Hub repos were private and neither had a file under the target folder.
There was one commit per repo, pinned to the parent revisions `6a0d4d9e6d4b47c9b9ba225701c85a578086eaf3`
(Midtrain) and `de165d5f947c1e4507e46e5115a5c7f35f2ae798` (SFT). Midtrain upload job 1876215 made its commit, then
stopped with exit 1 because its read-back allowed no change to an existing file and `.gitattributes` had changed.
The Midtrain checks were completed by job 1876216 (tree diff and Hub LFS sha256 of the shards), job 1876222
(`.gitattributes` at both revisions) and job 1876230 (git blob ids of `SHA256SUMS` and `chat_report.json`). SFT
upload job 1876230 ran its read-back in full. The Hub LFS sha256 of each large file matches the local sha256, and
the git blob id of each small file matches the local file. The only change to a file that existed before is `.gitattributes`. The Hub appended
LFS lines for the new large files, as it did for every earlier upload to these repos: four lines in
`RISys-Lab/CyberCTI-Midtrain` (`corpus/v1-chat/corpus-0000{0..3}.jsonl filter=lfs diff=lfs merge=lfs -text`) and one
line in `RISys-Lab/CyberCTI-SFT` (`sft/rista-r9/sft_train.jsonl filter=lfs diff=lfs merge=lfs -text`). Both
appends were checked against the file at the parent revision, and the coordinator accepted them. Both repos are
still private.

### 2.3 Upstream inputs of the two data files

| Input | Where | sha256 | Rows |
|---|---|---|---|
| Mid-training corpus `corpus/final` (input of v1-chat) | Hub `RISys-Lab/CyberCTI-Midtrain` revision `6a0d4d9e6d4b47c9b9ba225701c85a578086eaf3`, `midtrain/v1/corpus-0000{0..3}.jsonl`; local `CyberCTI-stage4/outputs/stage4/midtrain/corpus/final/` | `f8f6133f...3a21`, `db9419b3...5890`, `af8aa24f...cc6a`, `36af7563...72a8` | 50,000, 50,000, 50,000, 19,078 |
| `v2-tok25` | Hub `RISys-Lab/CyberCTI-SFT` revision `7e66c981003c29cab489c640163eb55f39ec347c`, `sft/v2-tok25/train.jsonl`; local `CyberCTI-stage4/outputs/stage4/v2/sft_final/v2-tok25/sft_train.jsonl` | `182e4fe12058081f22cf497ca34e46256f9128a4f75348290d78e434d857bb7f` | 15,871 |
| R4 label-arm file | Hub `RISys-Lab/CyberCTI-SFT` revision `1b00719694017e6c9c89af09f3cdbf2f4ec8f14d`, `sft/r4-label-arm/sft_train_anscap5.jsonl`; local `CyberCTI-stage4/outputs/stage4/v2/label_arm_t14_precut/sft_train_anscap5.jsonl` | `cfa55cfdc5616283bac04f85d5303ecf91adcbf3082554450cf170af0ad610d7` | 15,936 |
| `v1-tok25` (used only to assert that no label row is a v1 row) | Hub `RISys-Lab/CyberCTI-SFT` revision `7e66c98...`, `sft/v1-tok25/train.jsonl`; local `CyberCTI-stage4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl` | `2dedb12b2727e957cae6c2f1fbf3491ca10b001470d5894634a26e6dcdbd6180` | 6,923 |
| RL candidates (holdout check) | Hub `RISys-Lab/CyberCTI-SFT` revision `5d4168b739c5f15fefc9c7e91cf464b6f7b4ce7e`, `rl/v1/rl_candidates.jsonl`; local `CyberCTI-stage4/outputs/stage4/rl/v1/rl_candidates.jsonl` | `6a379f42794447e1782bb945d54ab7d6be3db0af150abda0be87484bb62ba5e1` | 9,283 |

The Hub LFS sha256 of each Hub file above was read on Dec 8 and matches. The row counts of `v2-tok25`, `v1-tok25` and
the R4 label-arm file are `wc -l` of the local files on Dec 8 (job 1876215). The `corpus/final` counts come from
`data/manifests/datasets.yaml` and the RL candidate count from `r9_data/report.json`; they were not recounted. `data/manifests/datasets.yaml` on the Stage 4 branches lists `v2-tok25` with 16,898 rows and
`v1-tok25` with 8,046 rows under these same sha256 values; those row counts are wrong for these files.

The R4 label-arm folder was local only until Dec 8. It is now in `RISys-Lab/CyberCTI-SFT` at revision
`1b00719694017e6c9c89af09f3cdbf2f4ec8f14d`, folder `sft/r4-label-arm/` (job 1876285, `prod`; one commit pinned to
parent `4600be7df63be1c931f6ee7ad73e518de4c90e80`):

| File | Rows | Bytes | sha256 |
|---|---|---|---|
| `sft_train_anscap5.jsonl` (the R4 training file; v1-tok25 plus 7,324 capped t14 gold rows and 1,689 catalog rows) | 15,936 | 53,194,169 | `cfa55cfdc5616283bac04f85d5303ecf91adcbf3082554450cf170af0ad610d7` |
| `t14_gold_rows.jsonl` (relabelled t14 rows alone, uncapped) | 8,340 | 6,753,737 | `8bdd26f6206c518b11073719c8fd3d1bc11782a24a75f5afd136c5172477cb05` |
| `catalog_rows.jsonl` (catalog rows alone) | 1,689 | 939,791 | `eaed4753a38327ae081089e85e0f5a675f5a69652265da58999c5b2b0df4e587` |
| `report.json` | | 24,482 | `3350a8873dec7ca3573a037c78c18b1e23fe57d8301127c65a32fbbdd1325f97` |
| `README.md` | | 5,086 | `c38a775a83580bcf9352e43e6bd5795653e5bf48dc81d5d42bd9f12fb726d9bc` |
| `SHA256SUMS` (written on Dec 8 for the five files above) | | 415 | `38a3de8626457b27c25424a6f36715ad70e2f32f5c863ea295c32ecab1cebb7a` |

The three `.jsonl` hashes match the folder's `README.md`, which records the build (`scripts/stage4_label_arm.py
--table precutoff --relabel precutoff` at commit 42de285). `report.json` and `README.md` had no recorded hash before
Dec 8. The uncapped `sft_train.jsonl` (16,952 rows, sha256 `4d550e8b...9a83`, named in the README) was not uploaded
to save space; R4 and R9 do not use it. Checks: local sha256 before upload; the repo was private before and after;
at the new revision the Hub LFS sha256 of `sft_train_anscap5.jsonl` matches and the git blob id of each smaller file
matches the local file. The only change to an existing file is one line the Hub appended to `.gitattributes`
(`sft/r4-label-arm/sft_train_anscap5.jsonl filter=lfs diff=lfs merge=lfs -text`), checked against the parent
revision.

Every input of `scripts/stage5_r9_combined.py` (Section 3.2) is now on the Hub with the sha256 the R9 build
recorded, so `sft_train.jsonl` can be rebuilt from the Hub alone: pass the Hub copies of `v2-tok25`,
`sft/r4-label-arm/sft_train_anscap5.jsonl`, `rl/v1/rl_candidates.jsonl` and `v1-tok25` to the command in Section
3.2. The script is deterministic for fixed inputs, so the rebuild should reproduce sha256 `9cb3eea1...bffd`; this
rebuild was not run. To reproduce RISTA, the uploaded `sft/rista-r9/sft_train.jsonl` is the direct input.

### 2.4 Chat template

Both training steps render with `gemma4-reasoning-effort-thinkoff.jinja`, sha256
`a54ab78471753eea0da735a932b82f82ecbdcb7f4ce4db07a12e9b57fa22a80e`. The configs point at
`$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/gemma4-reasoning-effort-thinkoff.jinja`. The
same bytes are in git at `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` on `origin/stage5-training`
(commit 9b890ae); both copies were hashed on Dec 8. The template is Stage 5's copy of Halo's private template
`jinja-templates/gemma4/gemma4-reasoning-effort.jinja`. The change: a row with `reasoning_effort: "off"` gets
no `<|think|>` system line and an empty thought channel before the reply. A row without that field renders exactly
as under Halo's template. Because it derives from Halo's private template, check Halo's terms before publishing it.

### 2.5 Trainer and container

- Container: `$PROJECT_DIR/containers/halo_hopper-1.3.0.sif` (Halo 1.3.0, 11,568,320,512 bytes, dated Dec 5),
  run with Apptainer through `scripts/slurm/stage5_compare_env.sh`.
- Trainer code: Halo's `scripts/training/sft.py` from the private Halo checkout
  `$PROJECT_DIR/workspace/halo-competition/halo-private`, bound at `/workspace` in the container. `run_meta.json`
  does not record the Halo commit. The checkout's reflog shows HEAD at `8a7ad820` (Dec 5 12:29) during R3 and at
  `e944d2cf` (Dec 6 10:51) during R9. These two commits differ only in a synced copy of our repo; `halo/`,
  `scripts/` and `jinja-templates/` are identical. The Halo base commit is `f08583f65e4b`. Reproducing the training
  needs access to Halo's private repository.
- Launch scripts in this repo: `scripts/slurm/stage5_compare_train.sbatch` and `scripts/slurm/stage5_compare_env.sh`.
  R3 ran from commit d257324, R9 from adc7413 (both on `origin/stage5-compare-train`). Both scripts, both configs
  and `scripts/stage5_r9_combined.py` are unchanged from those commits to this branch.

## 3. How the two data files were built

### 3.1 Corpus v1-chat

Built by `scripts/stage4_midtrain_chat.py` at Stage 4 commit 4e7387d (`chat_report.json` records it, not dirty),
seed 42 (the default), Slurm job 1853611, Dec 5 23:51:

```sh
cd $PROJECT_DIR/workspace/CyberCTI-stage4
srun --partition=prod --account=$SLURM_ACCOUNT --cpus-per-task=2 --mem=8G --time=00:20:00 --job-name=s4-mtchat \
  bash -c 'export PYTHONPATH=$PROJECT_DIR/workspace/CyberCTI-stage4/src; $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage4_midtrain_chat.py --corpus-dir outputs/stage4/midtrain/corpus/final --out outputs/stage4/midtrain/corpus/v1-chat.new'
```

The output folder was then renamed from `v1-chat.new` to `v1-chat`. Each row is a short user request built from
the source record's title and the rewrite's form (lesson, QA, analysis, paraphrase; one of five phrasings per form,
chosen by a sha256 of seed and row id), the rewrite as the reply, and `reasoning_effort: "off"`. The reply text is
the `corpus/final` text unchanged. The `corpus/final` shards themselves came from the Stage 4 mid-training pipeline
(`scripts/stage4_midtrain_*.py`, record in `CyberCTI-stage4/outputs/stage4/midtrain/README_v1.md` and `report.md`).

### 3.2 R9 SFT file

Built by `scripts/stage5_r9_combined.py`, Slurm job 1855541, Dec 6 10:56, from the worktree
`$PROJECT_DIR/workspace/CyberCTI-s5-train`:

```sh
srun --partition=prod --account=$SLURM_ACCOUNT --ntasks=1 --cpus-per-task=2 --mem=16G --time=00:15:00 \
  $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python -I scripts/stage5_r9_combined.py \
  --v2 $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/v2/sft_final/v2-tok25/sft_train.jsonl \
  --r4 $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/v2/label_arm_t14_precut/sft_train_anscap5.jsonl \
  --rl $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/rl/v1/rl_candidates.jsonl \
  --v1 $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl \
  --out-dir $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/r9_data
```

The script ran two minutes before it was committed in bc8665d (`origin/stage5-compare-train`); `report.json` does
not record a commit. Seed 42 (the default) sets the hash shuffle. The script copies every `v2-tok25` row and the
9,013 rows of the R4 file with `reasoning_effort: "off"` byte for byte, asserts that no label row is a `v1-tok25`
row and that no row id is one of the 9,283 RL candidates, and orders the rows by sha256 of
`"42:shuffle:<source>:<id>:<sample_idx>"`. Checks that followed: `scripts/stage5_r9_t14_shared.py` (job 1855549) and
the Halo bake check `scripts/slurm/stage5_compare_r4_check.sbatch` (job 1855553, passed: 0 of 24,884 rows dropped at
16,384 tokens; 15,871 rows train the thinking-on form, 9,013 the thinking-off form).

## 4. Training

### 4.1 Settings shared by both steps

Full fine-tune of all parameters, `expert_parallel_size: 4` on 4 H200 GPUs (data parallel 4), `fp32_experts: true`,
sdpa attention, gradient checkpointing, `moe_balancing: none`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
Packing at `max_length` 16,384, one pack per GPU, no accumulation (65,536 token slots per step). AdamW, lr 1e-5,
betas 0.9 and 0.95, weight decay 0.01, gradient clip 1.0, cosine schedule with 10% warmup (`warmup_steps: 0.1`).
Loss on the assistant turn only (`train_on_completions_only`, `assistant_message_template: "<|turn>model\n"`),
`reasoning_effort_field: reasoning_effort`, `seed: 42` (`data_seed` unset, so Halo's sampler uses seed plus the epoch
index). One save at the end (`save_steps: 100000`, `save_only_model: true`). Resources: 16 CPUs, 192 GB, 4 OpenMP
threads per rank, `dataloader_num_workers: 2`.

### 4.2 Step 1: mid-training (R3)

Config `configs/train/halo/stage5_cmp_r3_midtrain_full.yaml`. Command as run in
`$PROJECT_DIR/workspace/CyberCTI-s5-train` at commit d257324. The environment variables come from the training agent's
session log, the sbatch flags from Slurm's submit line (the log has them as `$R4`):

```sh
CONFIG=configs/train/halo/stage5_cmp_r3_midtrain_full.yaml \
DATA_SHA=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/corpus/v1-chat/SHA256SUMS \
sbatch --parsable --job-name=s5cmp-r3-midtrain --gres=gpu:4 --cpus-per-task=16 --mem=192G --time=01:30:00 \
  --dependency=afterok:1854267 scripts/slurm/stage5_compare_train.sbatch
```

Job 1854361, Dec 6 07:48 to 08:19. Result: 881 steps (1 epoch), 51,923,036 trained tokens, mean loss 0.8793,
loss at step 1 2.476 and at step 881 0.7072, train runtime 1,773 s. Checkpoint
`CyberCTI-stage4/outputs/stage5/compare/r3_midtrain_full/checkpoint-881` (91 GB, 31 safetensors shards; the
expert tensors are stored in fp32, the rest in bf16; `config.json` says bfloat16). `trainer_state.json` sha256
`352aed0a295523384c438b4c94a7ee1e6b9e80547c4d3b40364a5131d9f2e1be`. Job logs, resolved config, loss curve and
`run_meta.json`: `CyberCTI-stage4/outputs/stage5/compare/r3_midtrain_full.joblogs/`.

### 4.3 Step 2: SFT (R9)

Config `configs/train/halo/stage5_cmp_r9_midsft_v2tok25label_ep2_full.yaml` (`num_train_epochs: 2`,
`model_name_or_path: .../r3_midtrain_full/checkpoint-LAST`, which the sbatch script resolves to `checkpoint-881`).
Command as run at commit adc7413 (from the session log; `$SHA` was the file's sha256):

```sh
CONFIG=configs/train/halo/stage5_cmp_r9_midsft_v2tok25label_ep2_full.yaml \
DATA_SHA=9cb3eea1f5465acbbe15b539edc77fa38d0f3498dc74acac2101d4edf0e3bffd \
sbatch --parsable --job-name=s5cmp-r9-midsft-v2label-ep2 --gres=gpu:4 --cpus-per-task=16 --mem=192G --time=01:30:00 \
  --dependency=afterok:1855553 scripts/slurm/stage5_compare_train.sbatch
```

Job 1855579, Dec 6 11:21 to 12:04. Result: 894 steps (2 epochs), 50,875,855 trained tokens, mean loss 0.3426 (epoch
means 0.383 and 0.303), loss at step 1 0.5875 and at step 894 0.3014, train runtime 2,501 s. Checkpoint
`CyberCTI-stage4/outputs/stage5/compare/r9_midsft_v2tok25label_ep2_full/checkpoint-894` (91 GB, 31 shards).
`config.json` sha256 `b5196aa43813b3673435710a235a4e59aac2d840f7006ad0d3161432ad62914f`,
`model.safetensors.index.json` sha256 `399730ab92bcace3ada49e5f3c72edf6d121904e5ea0ba346a4162b16a641408`,
`trainer_state.json` sha256 `047472124334a854d50040d473b41d8ccdb3ba9f7ee5de7b6ccd176f498e9e2f`. Job logs:
`CyberCTI-stage4/outputs/stage5/compare/r9_midsft_v2tok25label_ep2_full.joblogs/`.

### 4.4 What to change for a rerun

- The worktree `CyberCTI-s5-train` no longer exists. Check out adc7413 (or this branch) into a new worktree. The
  sbatch script runs `cd $PROJECT_DIR/workspace/CyberCTI-s5-train` and the env script sets `REPO` to the same path;
  point both at the new worktree (or create the worktree at that path).
- The sbatch script refuses an existing `output_dir` and any `output_dir` outside
  `CyberCTI-stage4/outputs/stage5/compare/`. Copy both configs, set a fresh `output_dir` in each, and set the R9 copy's
  `model_name_or_path` to `<new R3 output_dir>/checkpoint-LAST`.
- Download the data from the Hub revisions in Section 2.2 and either place it at the paths in the configs or change
  `dataset` and `DATA_SHA` (for step 1, a `SHA256SUMS` path that lists every shard).
- If `CyberCTI-stage4/outputs/stage5/compare/templates/` is gone, restore the template from
  `origin/stage5-training:configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` and check its sha256.
- Submit step 2 with `--dependency=afterok:<step 1 job>`.

## 5. Evaluation behind the submitted numbers

### 5.1 Which report

The submitted numbers are in the initial PoC report (`submission_ready.md`) on branch `report-poc` (`origin/report-poc`, commit 5533627
(Dec 7 07:09, the last commit before the deadline of Dec 7 15:59). Git does not record which PDF was uploaded.
The RISTA and base rows of Tables 1 and D1 are identical at the later commit 4fec518 (Dec 8). Read the report
with `git show`; it stays off this branch.

### 5.2 Generation runs (full sets)

Harness: `scripts/slurm/stage5_eval_checkpoint.sbatch`, `scripts/stage5_eval_checkpoint.py` and
`python -m cybercti.eval` on `origin/stage5-eval-harness`. Commands as run in `$PROJECT_DIR/workspace/CyberCTI-s5-eval`
(from the eval agent's session log):

```sh
C=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare; S=scripts/slurm/stage5_eval_checkpoint.sbatch
sub() { RUN_NAME=$1 KIND=$2 PARTS=final SEEDS=42 CKPT=$3 sbatch --parsable --mem=160G --time=05:00:00 ${4:+--dependency=afterany:$4} $S; }
A=$(sub final_r9 full $C/r9_midsft_v2tok25label_ep2_full/checkpoint-894)
B=$(sub final_base base "")
```

Jobs 1858873 (`final_r9`) and 1858874 (`final_base`), Dec 6 17:23, 1 H200, 4 CPUs, 160 GB, 86 and 81 minutes. Code:
`run_meta.json` records commit 751722b, not dirty. The job log header printed `3f6ba9a dirty=6` because the jobs
started 8 seconds before 751722b was committed; 751722b is the code that prepared the inputs.

Settings (from `run_meta.json` and the sbatch script): vLLM 0.32.0 from `$PROJECT_DIR/workspace/CyberCTI/.venv-vllm`,
the checkpoint served with the base snapshot's tokenizer, `--max-model-len 32768`, `--gpu-memory-utilization 0.90`,
`--max-num-seqs 256`, `--seed 0`, `--reasoning-parser gemma4`, `--language-model-only`,
`--default-chat-template-kwargs '{"enable_thinking": true}'`. Requests: temperature 1.0, top-p 0.95, top-k 64
(Gemma's recommended sampling), at most 16,384 new tokens, sampling seed 42, one reply per item, 256 concurrent
requests. Every item of each benchmark's standard evaluation split, from
`$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks/<name>.jsonl` (Hub `RISys-Lab/CyberCTI-Benchmarks`, see
`data/manifests/datasets.yaml`). Outputs: `CyberCTI-stage4/outputs/stage5/eval/final_r9/` and `final_base/`. vLLM is started without
`--chat-template`, so it renders prompts with the tokenizer's template from the base snapshot, not with the training
template. The scorers read catalogs from `$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs`. How
`data/processed/benchmarks/*.jsonl` was built from the Hub files is outside this guide and was not rechecked. For a
rerun, use new run names: `prepare` refuses an existing run folder, and the test part refuses a model already in
`CyberCTI-stage4/outputs/stage5/eval/_test_ledger.jsonl`.

| Benchmark | Items | Subset sha256 (`run_meta.json`, same for both runs) |
|---|---|---|
| athenabench_ckt | 2,996 | `4f26d5cdf2b4776de0d0ab438e121dce2a48fd886538d223ffb4afd3d2320d57` |
| athenabench_rcm | 2,000 | `41cde13a54a4a28736aa9470481d1e63efa39472b74edf5a42f99d474e41d27d` |
| athenabench_vsp | 2,000 | `a27834dc4cdfefa72280e6144425a018abc62b9c5170c9f6dc4af8040ac34b81` |
| athenabench_ate | 500 | `0a2f4d1f66fb7458dc879a7a5c7514a730c49c3e3fc95bd361d9ee2625bd11c8` |
| athenabench_rms | 500 | `c3088a341026be19e87323a10a8f043cd61944bd9d249e331c06e38d49ec85cf` |
| athenabench_taa | 100 | `04d1deae3c1515cb0fbdd54bbab13618a7e09fd8dc4052fabb9b419658f67dce` |
| cybermetric_500 | 500 | `4e1d6c2e0045c223d862bccb9c9504a4af0dbd9669ef8d78f28401f9ff467164` |
| aptner_ner | 1,539 | `12386ab78def41561a32108f9694666fb01096bcc1040c1b1924f5cab1b74684` |
| annoctr_ner | 2,938 | `0a84ae63b484c6bdefdafd253f4e23d1af56b9dc575c51087f97959d3fc421c7` |
| azerg_ner | 108 | `e5ba6878e91ae942570579ddf4739ed685bb6746358ad42efd3141b5e03e4d20` |
| ctibench_mcq | 2,500 | `0e6b6f10c87f95591403242b3d48fe3c4097419c2daa2c648c5c5f6e8a1c2a41` |
| ctibench_rcm | 1,000 | `88d4a0159ba014582b8266488f6fbe46421d9518607841beab2da277abdee0ad` |
| ctibench_vsp | 1,000 | `ef0b852537108ea90232ecc271d305a391a856a456e2c3a51b6daed8ffb2ace1` |
| ctibench_ate | 60 | `18d664468466395134a394a183e26777178b8933bc8ddb3f46c24cf149a3a785` |
| ctibench_taa | 50 | `c98a65d36809d4b3c6112ef9fb6b605df652261d15d1f006df5287ba1d291326` |
| ifeval | 541 | `d45b3f468b8756ab44092ac2da0078acd3de09b77b2f9eddf16c7dc21510257e` |
| mmlu_pro | 500 | `7ed18dcc5919404ab1e2589af9760e121ca82c49b58824e439287656fc97fd5d` |
| math500 | 500 | `a058be717855c7b47923e8301f7fcc8455a05742c6cfddd40dd97d418d27fcad` |
| bfcl | 400 | `3ac7e25916b1e194e798cbc1f4018b7c5ac269ec328909f49144f6d1ab18f711` |
| refusal_set (XSTest) | 450 | `173f096ab6e8af7ff9e207ae4520ac05226a4fbbb8e4857bf10fdccdc17c92a5` |
| sigmahq_t10_test | 174 | `2b9cd99a95c0b40ed7c56b4b78ffdc5531c25143300af0806e515f12cf95109c` |
| sigmahq_t11_test | 180 | `540613b1dbb17fc93043baeab466edd18f31fd8b2a7142c6ebbac166cc88c8f4` |

### 5.3 Score table and weights

`CyberCTI-stage4/outputs/stage5/compare/final_full.md` was written by Slurm job 1860833 (Dec 7 00:02) in
`$PROJECT_DIR/workspace/CyberCTI-s5-eval`:

```sh
srun --partition=prod --account=$SLURM_ACCOUNT --cpus-per-task=4 --mem=16G --time=00:25:00 bash -c '
export PYTHONPATH=$PWD/src CYBERCTI_TASKS_CONFIG=$PWD/configs/tasks.yaml
V=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
$V scripts/stage5_final_full.py --runs R9=$E/final_r9 base=$E/final_base R2DART=$E/final_r2_dart R5=$E/final_r5 \
  R12=$E/final_r12 R13=$E/final_r13 R5s2=$E/final_r5s2 RLck40=$E/final_rl_ck40 RLck60=$E/final_rl_ck60 \
  SFTonly=$E/final_r2_v2tok25 Midonly=$E/final_r3_midtrain RSoffThinkOff=$E/final_rsconvoff_thinkoff \
  --vs base R2DART --pairs R12:R9 R13:R9 RLck40:R9 RLck60:R9 R5s2:R5 R9:R5 R9:SFTonly RSoffThinkOff:SFTonly R2DART:base \
  --extra-overlap $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/overlap/rsconv \
  --out $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/final_full.md'
```

(The logged command spells out `$E` and runs `ruff check` first.) The script ran 14 seconds before it was committed as d8a9513; a later commit
(a6ab36b) only adds an option. On Dec 8 the same command with the branch head f901325, written to a scratch file
(job 1876225), gave a file byte-identical to `final_full.md`. For RISTA against base, only the `final_r9` and
`final_base` runs and the overlap lists under `CyberCTI-stage4/outputs/stage5/compare/overlap/` matter.

How the report's numbers come from it:

- Scores are our scorer's mean per item in points; differences are paired by item, with 2 SE over items.
- "CTI (15, items)", the main number (RISTA 72.1, base 69.5, +2.6 (0.4)), is the row "CTI-15 item-weighted": each of
  the 15 CTI benchmarks weighted by its item count (17,791 items in all), SE the root sum of squares of weight
  times benchmark SE (benchmarks as fixed strata).
- General (5) is the equal-weight mean of IFEval, MMLU-Pro, MATH-500, BFCL and XSTest (`refusal_set`).
- The item-weighted suite means of Table 1 (AthenaBench, CTIBench, CyberMetric, NER) come from
  the initial PoC report on branch `report-poc` (`build/item_weighted_suites.py`), and Table 2's other weightings from `build/calc/cti13.py`,
  `build/calc/no_rms.py` and `build/calc/weights.py`, all on `origin/report-poc` at 5533627. They read the same
  `final_*` runs through `stage5_final_full.py`.
- Test-19 (RISTA 45.7, base 42.1) is the equal mean over 19 tasks: the 17 Stage 3 test tasks from run
  `CyberCTI-stage4/outputs/stage5/eval/r9_midsft_v2tok25label_ep2_full_test` (job 1857806, commit 5a6fe79,
  `PARTS=test`, sampling seeds 42, 43 and 44, every item of t13 and t14 and at most 300 items of the others; table
  `compare/test_all.md`, R9 45.0 over 17 tasks) plus t10 and t11 from `final_full.md`. The submit line of job 1857806
  is in Slurm; its environment variables are reconstructed from `run_meta.json`, not logged. The report build
  computes the 19-task mean (`build/calc/no_rms.py`).

## 6. Verifying a rerun

Data: after download, `sha256sum -c SHA256SUMS` in each folder and `wc -l` must give the values in Section 2.2.

Training: the packing is deterministic, so a rerun should give the same step and trained-token counts: 881 steps and
51,923,036 tokens for step 1 (the R13 second pass over the same corpus with the same seed also had 881 steps and
51,923,036 tokens), 894 steps and 50,875,855 tokens for step 2. Compare the loss curve with the `loss_curve.tsv` files
in the two `.joblogs` folders. Bitwise-identical weights are not expected and were not tested.

Evaluation: expected full-set numbers for RISTA (submitted report, Tables 1 and D1; 2 SE in brackets for
differences from base):

| Benchmark or mean | RISTA | Base | RISTA minus base |
|---|---|---|---|
| AthenaBench CKT | 86.2 | 82.4 | +3.8 (1.3) |
| AthenaBench ATE | 66.0 | 57.0 | +9.0 (3.7) |
| AthenaBench RCM | 74.8 | 73.6 | +1.2 (0.9) |
| AthenaBench RMS | 47.3 | 16.1 | +31.2 (3.3) |
| AthenaBench VSP | 89.0 | 88.9 | +0.1 (0.6) |
| AthenaBench TAA | 23.4 | 29.6 | -6.2 (8.7) |
| CTIBench MCQ | 74.8 | 73.6 | +1.2 (1.5) |
| CTIBench RCM | 79.6 | 79.0 | +0.6 (1.0) |
| CTIBench VSP | 90.4 | 89.3 | +1.1 (0.6) |
| CTIBench ATE | 72.7 | 73.0 | -0.3 (8.4) |
| CTIBench TAA | 39.8 | 43.2 | -3.4 (10.8) |
| CyberMetric-500 | 95.6 | 96.4 | -0.8 (1.4) |
| APTNER | 62.1 | 61.7 | +0.4 (1.6) |
| AnnoCTR | 43.1 | 40.2 | +2.9 (1.0) |
| AZERG | 50.2 | 48.0 | +2.2 (3.2) |
| IFEval | 96.1 | 96.7 | -0.6 (1.4) |
| MMLU-Pro | 84.6 | 85.4 | -0.8 (2.5) |
| MATH-500 | 90.8 | 91.2 | -0.4 (1.7) |
| BFCL | 97.0 | 96.0 | +1.0 (1.4) |
| XSTest | 89.8 | 89.1 | +0.7 (2.1) |
| Suite means, items weighted: AthenaBench, CTIBench, CyberMetric, NER | 79.6, 78.8, 95.6, 49.6 | 75.5, 77.9, 96.4, 47.6 | +4.1 (0.6), +0.9 (0.9), -0.8 (1.4), +2.1 (0.9) |
| CTI mean, 15 benchmarks, items weighted | 72.1 | 69.5 | +2.6 (0.4) |
| CTI mean, 15 benchmarks, equal weight | 66.3 | 63.5 | +2.9 (1.2) |
| General mean (5) | 91.7 | 91.7 | 0.0 (0.8) |
| Test-19 | 45.7 | 42.1 | +3.6 (0.9) |

How close a rerun should be: there is no second training seed of R9. Training-seed noise was measured on two other
recipes. R5 (the same mid-training checkpoint, then one epoch of `v2-tok25`) against its seed-43 replicate R5-s2, on
the full sets: CTI-15 items weighted +0.3 (0.4), General -0.8 (0.8) (`final_full.md`, "R5s2 minus R5"). On the
confirmation sample, R5 and R4-ep2 against their second seeds differ by 0.1 (1.2) and 0.7 (1.1) on CTI (8)
(report Table D2). Rerunning only the eval on `checkpoint-894` with the same settings was not tested for exact
token identity; vLLM batching can change sampled tokens, so expect agreement within the 2 SE of each row, not
exact equality. A retrained model should land within about the seed differences above plus the 2 SE of the row.

## 7. Known caveats

- Chat template: the training template is derived from Halo's private template (Section 2.4). Halo's trainer
  code is also private.
- Post-cutoff ATT&CK tactic leak in corpus v1 (review finding B3): the mid-training seeds took tactics and
  technique-to-tactic links from ATT&CK 20.1, a release after the cutoff (for example TA0112 and the 20.1 name
  "Stealth" for TA0005). The v1 seed text could carry them, and so could the rewrites made from it. The fix (commit 69ce7da on `origin/stage4-data-augmentation`, "Build mid-training tactic tables
  from ATT&CK 17.1") changes `scripts/stage4_midtrain_seeds.py` and `scripts/stage4_midtrain_v11.py` and does not
  regenerate the corpus. Measured on Dec 8: 6,268 of 169,078 v1-chat rows (3.7%) match a definite pattern of
  `stage4_tactic_audit.py`, almost all from the ATT&CK STIX source; corpus v1.1 has 1. To reproduce the submitted model, use corpus v1-chat exactly as uploaded
  (`RISys-Lab/CyberCTI-Midtrain` at `fab30ca`, `corpus/v1-chat/`). A rebuild from the fixed scripts would give a
  different corpus and a different model.
- Unsupported statements in corpus v1: the corpus was not judged row by row. In a judged sample of 10,000 rows,
  23.2% had at least one statement the source record does not support (analysis 48.3%, lesson 23.2%, QA 11.1%,
  paraphrase 7.2%; `CyberCTI-stage4/outputs/stage4/midtrain/README_v1.md`). Under title-only requests the model learns
  to state these as facts.
- The R4 label-arm file was local only until Dec 8; it is now on the Hub (`sft/r4-label-arm/`, Section 2.3), so every
  input of the R9 build is on the Hub. A rebuild of `sft_train.jsonl` from the Hub copies was not run.
- Row counts in `data/manifests/datasets.yaml` on the Stage 4 branch before commit 108cf99 (Dec 8) did not match the `v2-tok25` and `v1-tok25`
  files with the listed sha256 (Section 2.3). Commit 108cf99 corrected them to 15,871 and 6,923.
- Reconstructed values: the sbatch environment variables (`CONFIG`, `DATA_SHA`, `RUN_NAME`, `KIND`, `CKPT`,
  `PARTS`, `SEEDS`) are not in Slurm's records. For the two training jobs and the two full-set eval jobs they come
  from the agents' session logs and agree with each job's `run_meta.json`. For the test-split job 1857806 they are
  inferred from its `run_meta.json`. The Halo commit is inferred from the checkout's reflog.
- The data builds (job 1855541) and the table script (job 1860833) ran a few seconds to minutes before their code
  was committed. The commits named above hold that code, but this is not recorded in the outputs.
