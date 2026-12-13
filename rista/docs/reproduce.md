# Reproducing RISTA

RISTA is `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) after four training stages, each a full fine-tune of all parameters with the Halo framework (`whitehalo==1.3.0`):

| Stage | What it trains | Released model | Kept checkpoint |
|---|---|---|---|
| MT | Mid-training on a CTI corpus plus general replay, 1 epoch | RISys-Lab/RISTA-Gemma-4-26B-A4B-MT | step 5,077 (last) |
| SFT1 | SFT Stage 1, short answers with thinking off, 1 epoch | RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT1 | step 2,644 (last) |
| SFT2 | SFT Stage 2, reasoning traces with thinking on, 2 epochs | RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT2 | step 4,060 (last) |
| RL | GRPO with verifiable rewards, 200 steps | RISys-Lab/RISTA-Gemma-4-26B-A4B | step 200 |

Each stage starts from the checkpoint of the stage before it. Every training config uses `seed: 42`. The training data are public in `RISys-Lab/RISTA-Datasets` (configs `mt`, `sft1`, `sft1_cc_by_sa`, `sft2`, `sft2_cc_by_sa`, `rl`) and the CTI-19 benchmark is public in `RISys-Lab/RISTA-Benchmark` (see the [Hugging Face collection](https://huggingface.co/collections/RISys-Lab/rista-robust-intelligence-security-threat-analysis)).

This document gives the environment, data, training commands, evaluation command, item generator and expected results. All numbers come from the recorded runs. Section 7 lists what was not checked.

## 1. Environment

### 1.1 Hardware used

All four stages ran on one cluster node each, with 8 NVIDIA H200 GPUs and 64 CPU cores per node. The cluster has no Docker, so the Halo images ran under Apptainer (Section 1.3).

| Stage | GPUs | CPUs | RAM | Wall time | GPU hours |
|---|---|---|---|---|---|
| MT | 4 x H200 | 16 | 192 GB | 3 h 48 min | 15.2 |
| SFT1 | 4 x H200 | 16 | 192 GB | 2 h 08 min | 8.6 |
| SFT2 | 4 x H200 | 16 | 192 GB | 2 h 55 min | 11.7 |
| RL | 5 x H200 (4 trainer, 1 rollout server) | 20 | 320 GB | 13 h 18 min | 66.5 |
| Total | | | | 22 h 09 min | 102 |

Wall times are the Slurm job times, including model loading and checkpoint saving. Each evaluation run uses 1 x H200. One public-suite run of RISTA took 55 min for seed 42 and 1 h 48 min for seeds 43 and 44 together.

### 1.2 Python environments (evaluation, data, scoring)

Two uv virtual environments on Python 3.12:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[dev]"

uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python "vllm==0.32.0" pyarrow openai huggingface-hub pyyaml pydantic
uv pip install --python .venv-vllm/bin/python -U "transformers>=5.22"
uv pip install --python .venv-vllm/bin/python --no-deps -e .
```

There is no uv lockfile. The exact package sets used for the reported evaluations are frozen in `configs/modal/eval_client_requirements.txt` (`.venv`, the scoring client) and `configs/modal/eval_vllm_requirements.txt` (`.venv-vllm`, the server). Key versions:

| Package | `.venv` | `.venv-vllm` |
|---|---|---|
| Python | 3.12.13 | 3.12.13 |
| torch | 2.9.1+cu130 | 2.13.0 (CUDA 13.0) |
| vllm | | 0.32.0 |
| transformers | | 5.25.1 |
| datasets | 5.2.0 | |
| huggingface-hub | 2.5.0 | 2.5.0 |
| openai | 3.63.0 | 3.63.0 |
| regex | 2026.12.2 | 2026.12.2 |
| numpy | 2.5.4 | 2.5.5 |

`env/README.md` records the venvs. The training itself does not use these venvs.

### 1.3 Training framework: Halo images

Training uses the Halo 1.3.0 images and Halo's own entry points, with our configs in `configs/train/halo/`:

- Trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (PyTorch 2.11, CUDA 13, Flash Attention 3; the RL trainer uses TRL 1.14.2 from this image).
- Rollout image `public.ecr.aws/whitecircle/halo:vllm-0.32.0` (RL only).
- A checkout of the Halo repository (`competition` branch, `whitehalo==1.3.0`) mounted at `/workspace` in the container. SFT and mid-training run Halo's `scripts/training/sft.py`. RL runs our `scripts/stage5_rl_online.py`, which registers our reward (`src/cybercti/rl_reward.py`, our evaluation scorer) with Halo and then runs Halo's `scripts/training/grpo/online.py` unchanged.

On a Docker host, the container settings we used translate back to:

```sh
docker run --gpus all --ipc=host \
  -v <halo checkout>:/workspace -w /workspace \
  -v <this repo>:<this repo> -v <data and checkpoints>:<same path> \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HUB_OFFLINE=1 -e WANDB_MODE=disabled \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 <command>
```

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is required: a full fine-tune at expert parallel size 4 ran out of memory without it. Our runs logged to Weights & Biases (`report_to: wandb`); set `WANDB_MODE=disabled` to skip it.

### 1.4 Chat templates

| Stages | Template in the config | Where it is |
|---|---|---|
| MT, SFT1 | `gemma4-reasoning-effort-thinkoff.jinja`, sha256 `a54ab78471753eea0da735a932b82f82ecbdcb7f4ce4db07a12e9b57fa22a80e` | `configs/train/templates/` in this repository |
| SFT2, RL | `/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja` | shipped with the Halo checkout |
| Released models, evaluation | `configs/release/chat_template_thinking_on.jinja`, sha256 `221b0ce039328e43885b8ff15d165adf76b66d534824abe94a9c345c769bcbb0` | this repository; the base model's template with thinking on by default |

The thinking-off template is Halo's template with one change: a row with `reasoning_effort: "off"` gets no thinking system line and an empty thought channel before the reply. Rows without that field render as under Halo's template.

## 2. Data

The recommended input for every stage is the public release in `RISys-Lab/RISTA-Datasets` (six zstd Parquet configs containing 100% of the exact trained rows, zero rows dropped). The table gives the exact JSONL files each run trained on, their row counts and their sha256. Every training job checked these sha256 values before it started (Section 3), and they were checked again on Dec 13 (`sha256sum -c`, all match).

| Stage | Release config | Trained file | Rows | sha256 |
|---|---|---|---|---|
| MT | `mt` | `midtrain-00000.jsonl` to `midtrain-00011.jsonl` (12 shards) | 591,333 | see below |
| SFT1 | `sft1` | `sft_stage1.jsonl` | 298,178 | `50482c52654228ca98ec92e685bcf98ecd2b59aeebff56089d33e9b8bb3ad1df` |
| SFT1 | `sft1_cc_by_sa` | `sft_stage1_annoctr_cc_by_sa_off.jsonl` | 3,025 | `be1180a1548457a1867666eccdc81ec85f6ea3c2d3a961448fd6e2de7b5cc950` |
| SFT2 | `sft2` | `sft_train.jsonl` | 85,679 | `d7462256b1fb3acf122a68ad6bc8d63db1d39474ff2df4c1a6e05feab2c5a7d1` |
| SFT2 | `sft2_cc_by_sa` | `sft_stage2_cc_by_sa_v5.jsonl` | 6,821 | `a8f095463c6a6844c30e765d6a819cc3933a47b0c19524909034f91c16f3fe3f` |
| RL | `rl` | `train_items.jsonl` | 3,200 | `d2d7a57115dcee38bb23525299b08243eb67bcc04876635fb17b8fd3c1f12ebe` |

MT shards (591,333 rows: 513,454 CTI rewrites and 77,879 general replay rows, general capped at 30% of reply characters). The `SHA256SUMS` file that lists them has sha256 `c31c788c171aa48ae833b7d8ac2f72c2eec52e47e0804821c3cf29117af00d6e`.

```
8a37ca3bda8e614e57579884e16c75606fda0d9010e3327651f0318d72455b81  midtrain-00000.jsonl
0e40aea86104e346df4864ea3cfe912d70a50637ad5c16416d290f8cad7f4b29  midtrain-00001.jsonl
3df89844ee6e4573c1969b2348eee06e45da8b5f6c9843948c7b78c232897878  midtrain-00002.jsonl
3cfd9f0983c6d64e7324b5380231496325cabaa67a239de85b590ec1eb0adc6e  midtrain-00003.jsonl
2318d67b44dc20413218b8ebdbd246b7e820ff00582cc4fe5f7f2ee888f8b252  midtrain-00004.jsonl
7f5dad87cdd25207467f2ebbc8344edff9e6d259e86b932f40fb82b6305ff13a  midtrain-00005.jsonl
a99e16aa8480c353e07be95416e393b1f2ee735a346e5062de9763b84c423195  midtrain-00006.jsonl
f3e5ee0737414fdbd40f303920d99e45303e3bffba7fa9cb6520d413597f5f9b  midtrain-00007.jsonl
6d334a715e5cee1e3634df9831171f0dedddf0d69ec1aa81347e688ee980fcff  midtrain-00008.jsonl
2aa1d1d5e760e621167bd46b0ae09ce0510e7247e102b7f7bbb2e00cc319143c  midtrain-00009.jsonl
f9c28b3105a934d3b61abfafe6a998427c82cbce42114a64f9caeba75d5d8464  midtrain-00010.jsonl
02337bfd0f388af2ebaa522246192323b13b7267c6e77219f06f7447bc5b69dd  midtrain-00011.jsonl
```

The SFT1 and SFT2 `SHA256SUMS` files have sha256 `7053217bb5d01b7709517f03acccfdedc9e8c605f9b0afb1f91ab07f5379f7f2` and `9467c251ae94ce60a846b65409bdd36d37fddf8898aa50c397b2a46e94ce0bff`. The training configs read JSONL with a `messages` field (and `reasoning_effort` for thinking-off rows); the RL file has the fields `id`, `task`, `prompt`, `reward_ref`, `base_n_pass` and `base_n`. `RISys-Lab/RISTA-Datasets` stores these rows in zstd Parquet with exact row parity (convert back to JSONL for Halo and verify row counts against the table above). For SFT1, the two files contain 301,203 rows (`298,178 + 3,025`), of which Halo kept 299,845 rows within the 16,384-token `max_length` filter during training.

What each file holds:

- MT: Gemma 4's own rewrites (lesson, Q&A, paraphrase, synthesis) of ATT&CK, CWE, CAPEC, NVD, GitHub advisories, NIST, detection rule repositories (Sentinel, Splunk, Atomic Red Team), MISP galaxies, CISA advisories and structured facts from vendor CTI reports, plus general replay from Nemotron-Cascade-2 SFT data. All rows are rendered thinking off with loss on the reply.
- SFT1: short thinking-off answers for the CTI tasks plus general replay; the AnnoCTR rows (CC-BY-SA 4.0) are a separate file.
- SFT2: verified reasoning traces for the CTI tasks (from Gemma 4 itself, and from DeepSeek teachers for items it could not solve), template rows for Procedure→Mitigations, knowledge MCQ, ATT&CK technique extraction and mitigation scenarios, tool calls and math, plus general rows; 92,500 rows, about 130M tokens, 32.8% general. AnnoCTR and AZERG rows (CC-BY-SA) are a separate file.
- RL: 3,200 prompts with a reference answer: CTI task items and general verifiable prompts (instruction following, MCQ, math), selected by a hardness prescreen on the SFT2 checkpoint (8 samples per item; only items whose rewards differ within the group are kept).

Building the data from scratch. The build scripts are in `scripts/` (MT: `scaleup_midtrain_v2_mix.py` and the generation scripts it reads from; SFT1: `scaleup_build_sft_stage1.py`; SFT2: `v5_assemble.py`; RL: `scaleup_rl_v3.py select`). A rebuild does not give the same bytes from public inputs alone: MT and SFT2 contain model generations (Gemma 4 sampled with vLLM, and paid teacher APIs for SFT2), and the vendor-report pages behind the Tier-2 MT rows are kept local and never published (only facts extracted from them are used). To reproduce RISTA, train on the released files.

## 3. Training

### 3.1 Settings shared by MT, SFT1 and SFT2

Full fine-tune, `expert_parallel_size: 4` on 4 GPUs, `fp32_experts: true`, sdpa attention, `moe_balancing: none`, gradient checkpointing. Packed rows of `max_length` 16,384 tokens, one pack per GPU, no gradient accumulation (65,536 token slots per step). AdamW with learning rate 1e-5, betas 0.9 and 0.95, weight decay 0.01, gradient clip 1.0, cosine schedule with 10% warmup (`warmup_steps: 0.1`). Loss on the assistant turn only (`train_on_completions_only: true`, `assistant_message_template: "<|turn>model\n"`), `force_chat_template: true`, `pad_token: <pad>`. `seed: 42`. Model-only saves.

| Stage | Config | Start | Epochs | Steps | Saves |
|---|---|---|---|---|---|
| MT | `configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml` | `google/gemma-4-26B-A4B-it` at the pinned revision | 1 | 5,077 | every 1,000 steps and the last |
| SFT1 | `configs/train/halo/scaleup_sft_stage1_v3_full.yaml` | MT checkpoint-5077 | 1 | 2,644 | last only |
| SFT2 | `configs/train/halo/scaleup_sft_stage2_v5_ep2_full.yaml` | SFT1 checkpoint-2644 | 2 | 4,060 | last only |

MT and SFT1 use the thinking-off template with `reasoning_effort_field: reasoning_effort`. SFT2 uses Halo's template, so its rows train the thinking-on form.

The configs hold absolute paths from our cluster in these keys: `model_name_or_path`, `dataset`, `chat_template`, `output_dir`, and for RL also `rewards[].catalog_dir` and `rewards[].tokenizer_path`. Point them at your copies of the base model, the data files, the template and an empty output folder. Every other key is as trained.

Command, inside the trainer image with the Halo checkout as the working directory (one run per stage, 4 GPUs):

```sh
torchrun --standalone --nproc_per_node=4 scripts/training/sft.py <config.yaml>
```

Our cluster launcher was `scripts/slurm/stage5_compare_train.sbatch`, for example for MT:

```sh
CONFIG=configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml DATA_SHA=<folder>/SHA256SUMS \
  sbatch --job-name=su-midtrain-v2d --gres=gpu:4 --cpus-per-task=16 --mem=192G --time=05:00:00 \
  scripts/slurm/stage5_compare_train.sbatch
```

It checks each dataset file against `DATA_SHA` (a `SHA256SUMS` file), refuses a non-empty output folder, copies the config next to the run, gives each rank 4 OpenMP threads and runs the `torchrun` line above in the container. SFT1 and SFT2 used the same line with their config and `SHA256SUMS`. The Slurm launchers and their environment files (`scripts/slurm/stage5_compare_env.sh`, `scripts/slurm/stage5_rl_env.sh`) hard-code our cluster's paths and image files; read them as the record of what ran, and use the plain commands on other machines.

### 3.2 RL

Config `configs/train/halo/scaleup_rl_v5_grpo.yaml`, starting from SFT2 checkpoint-4060. Plain GRPO with the DAPO loss: no KL term (`beta: 0.0`), clip 0.2 and 0.28 (`epsilon`, `epsilon_high`), rewards scaled per group, 8 replies per prompt at temperature 1.0, truncated replies masked, 8,192 new tokens at most, prompts up to 4,096 tokens. Each step uses 32 prompts (256 replies: 1 per GPU, 64 accumulation steps, 4 data-parallel ranks). Learning rate 1e-6, constant after 5 warmup steps, betas 0.9 and 0.95, clip 1.0. 200 steps cover the 3,200 rows twice (2 epochs). `seed: 42`. Saves every 50 steps. The reward is our evaluation scorer on the reply's answer (`reward_mode: score`, a graded score in [0, 1]) for CTI items, and exact match, MCQ letter or IFEval checks for the general rows.

Launch on one node with 5 GPUs. First the rollout server on the fifth GPU, in the rollout image:

```sh
CUDA_VISIBLE_DEVICES=4 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL \
vllm serve <SFT2 checkpoint-4060> --port $PORT --tokenizer <base model> --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 --dtype auto --max-model-len 16384 \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --enable-prefix-caching --seed 0
```

Then the trainer on the first four GPUs, in the trainer image, with this repository's `src` on `PYTHONPATH`:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=/workspace:<this repo>/src CYBERCTI_RL_LOG_DIR=<log dir> \
HALO_VLLM_GENERATION_TIMEOUT_SECONDS=3600 DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL OMP_NUM_THREADS=4 \
torchrun --standalone --nproc_per_node=4 <this repo>/scripts/stage5_rl_online.py \
  configs/train/halo/scaleup_rl_v5_grpo.yaml \
  --max_steps=200 --output_dir=<out> --vllm_server_port=$PORT --vllm_group_port=$((PORT + 10000))
```

Our cluster launcher was:

```sh
RUN=scaleup_rl_v5_grpo STEPS=200 CONFIG=configs/train/halo/scaleup_rl_v5_grpo.yaml OUT_ROOT=<out root> \
  WANDB_MODE=online sbatch --time=20:00:00 scripts/slurm/stage5_rl_train_5gpu.sbatch
```

`DRY_RUN=1` makes it stop after the config and checkpoint checks.

### 3.3 Which checkpoint was kept

- MT, SFT1 and SFT2 keep their last checkpoint. The stage and data versions were chosen among side runs: the 1-epoch MT over a 2-epoch MT and a knowledge-continuation line (dev set and a recall probe), and SFT2 data version v5 over v5.1 and v5.1 with extra NER rows (a rule fixed before the results, applied to the public full sets with seed 42; v5.1 and v5.1 + NER did not pass).
- RL: the rule, written before the first RL result, picks on the dev split only. Take the RL step with the best dev CTI mean over the 19 tasks (3 sampling seeds), provided it is not below SFT2 by more than 1 SE and its general mean is within 3 points of SFT2; ties within 1 SE go to the later step. Against SFT2 (dev CTI mean 55.53), steps 50, 100, 150 and 200 scored +1.2, +0.8, +1.0 and +2.35 points (2 SE 1.9, 2.8, 2.2, 2.58), with general +1.1, +0.9, +1.6 and +1.5. Step 200 is the best eligible step and the latest. An SDPG arm had higher dev CTI means at steps 150 and 200 but lost 14 points of general skill and was not eligible. Test sets and the CTI-19 benchmark played no part in the pick.

The released models are these checkpoints converted to bfloat16 (the checkpoints keep the expert weights in float32), with the release chat template. A short dev check of the converted and templated RL model matched the checkpoint within noise (0.585 vs 0.570 on 283 items, 2 SE 0.026).

## 4. Evaluation

### 4.1 Settings

| Setting | Value |
|---|---|
| Server | vLLM 0.32.0, one H200, `--max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 256 --seed 0 --reasoning-parser gemma4 --language-model-only` |
| Prompt | the base model's chat template (`--tokenizer google/gemma-4-26B-A4B-it` at the pinned revision) with `--default-chat-template-kwargs '{"enable_thinking": true}'`, and our harness's JSON reply prompt for every benchmark |
| Sampling | temperature 1.0, top_p 0.95, top_k 64, 16,384 new tokens, thinking on |
| Repeats | sampling seeds 42, 43 and 44, one reply per item and seed; item scores are averaged over the seeds before any mean or paired difference |
| Scoring | our strict scorer (`cybercti.scoring`); a reply that does not parse scores 0 |

RISTA is a reasoning model and is evaluated with thinking on. With thinking off it answers at once and loses most of its general reasoning; we report that separately and do not use it in the headline.

### 4.2 One command

`scripts/reproduce_eval.sh` serves a model, runs the public suite and CTI-19 over the 3 seeds and writes the tables:

```sh
scripts/reproduce_eval.sh eval base base
scripts/reproduce_eval.sh eval rista RISys-Lab/RISTA-Gemma-4-26B-A4B
scripts/reproduce_eval.sh table rista
```

`--dry-run` prints every command without running anything, and `--help` lists the options (output folder, seeds, input folders). Each `eval` call needs one H200. The public suite over 3 seeds took 2 h 44 min for RISTA and 4 h 00 min for Gemma base (two jobs each); CTI-19 took roughly 1 h 15 min per seed. The outputs are `outputs/reproduce/<name>/final/` and `cti19/` (per-item predictions per seed, `summary.md`, `summary.json`), `outputs/reproduce/tables/public_3seed.md` and `outputs/reproduce/tables/cti19_3seed.md`.

Inputs it needs:

- the public suite as JSONL under `data/processed/benchmarks/`, built from the upstream sources by `scripts/build_actor_benchmarks.py`, `scripts/build_core_cti_benchmarks.py`, `scripts/build_cti_extraction_benchmarks.py` and `scripts/build_general_safety_benchmarks.py` (they pin the upstream revisions), plus the SigmaHQ test files `sigmahq_t10_test.jsonl` and `sigmahq_t11_test.jsonl`, which are also in RISys-Lab/RISTA-Benchmark;
- the CTI-19 task files (`t01_test.jsonl` to `t19_test.jsonl`) from RISys-Lab/RISTA-Benchmark, in a folder given by `CTI19_DIR`;
- the reference catalogs under `data/raw/catalogs/` (ATT&CK, CWE, CAPEC, CVSS 4.0 tables) from `scripts/download_catalogs.py`.

### 4.3 How the 3-seed tables were made

The reported runs used the same server flags and client. Seed 42 and seeds 43 and 44 ran as two jobs per model, through `scripts/slurm/stage5_eval_checkpoint.sbatch` with `KIND=full PARTS=final`. The public table is `scripts/stage5_final_full.py`, called with both run folders of each model joined by `+` (`--runs base=<seed 42 run>+<seeds 43,44 run> RISTA=<...> --vs base`). It reads every `final/predictions_seed*.jsonl`, averages each item over its seeds, and reports per benchmark the mean with 2 SE over items, paired differences with 2 SE, the aggregates (CTI-15 equal weight, CTI-13, CTIBench-3, CTI-15 item-weighted and suite-weighted, general mean) and the spread of the per-seed means. Its "Overlap removed" section drops items on our training-overlap lists, which are not shipped; the wrapper passes an empty list folder, so that section repeats "All items". The wrapper's `table` step run on our saved predictions of Gemma base and RISTA reproduces the "All items" numbers of Section 6 exactly.

The CTI-19 table was built by `scripts/cti19_table.py` from per-task results of the benchmark build (17 tasks) and the public-run predictions (t10, t11), with seeds averaged per item and 2 SE stratified by task. The wrapper computes the same per-task means and the equal-weight CTI-19 mean from the `summary.md` files; it gives no 2 SE.

## 5. Item generator

The task generators are in `src/cybercti/tasks/` (one module per task, `generate(ctx)` deterministic for a given context). One command builds items for any set of tasks:

```sh
python -m cybercti.data.build --tasks all --cutoff 2025-07-01 --seed 42 --out-dir <folder>
```

It writes `<task>_<split>.jsonl` and `build_report.json` (counts, date ranges, cutoff, seed, git commit). Records dated on or after the cutoff go to the test split; `--seed` changes sampling while the splits stay fixed. Fresh test items come from records published after the cutoff, so a newer download of the sources gives new items. The generator reads the raw sources under `data/raw/`: the catalogs from `scripts/download_catalogs.py` and the source repositories and feeds listed in `scripts/slurm/stage3_fetch_sources.sbatch` (git and curl only; the script records each upstream commit). Our frozen test split was then deduplicated against training data with `python -m cybercti.data.dedup` (`scripts/slurm/stage3_freeze.sbatch`).

What does not exist: a single command that fetches the sources and emits a fresh, deduplicated test set, and a separate generator for the items that benchmark v2 added after the cutoff for Attribution, Actor profile (cited) and Sigma rule writing. Those items were built once from newer ATT&CK and SigmaHQ records with model-assisted labelling and checks, and they are released as files in RISys-Lab/RISTA-Benchmark.

## 6. Expected results

Public suite, every item, 3 seeds, thinking on, points with 2 SE over items in brackets:

| Aggregate | Gemma base | RISTA | RISTA minus base |
|---|---:|---:|---:|
| CTI-15 equal weight | 63.1 | 70.5 | +7.3 (0.9) |
| CTI-13 (without CTIBench ATE and TAA) | 64.1 | 72.9 | +8.8 (0.6) |
| CTI-15 item-weighted (17,791 items) | 69.5 | 77.7 | +8.1 (0.4) |
| CTI-15 suite-weighted | 68.7 | 74.3 | +5.5 (0.8) |
| General mean (5 benchmarks) | 91.9 | 91.0 | -0.9 (0.6) |

| Benchmark | Items | Gemma base | RISTA |
|---|---:|---:|---:|
| AthenaBench CKT | 2,996 | 82.5 (1.3) | 87.7 (1.0) |
| AthenaBench RCM | 2,000 | 73.5 (1.7) | 75.1 (1.7) |
| AthenaBench VSP | 2,000 | 89.0 (0.5) | 89.8 (0.6) |
| AthenaBench ATE | 500 | 56.3 (3.8) | 81.3 (3.0) |
| AthenaBench RMS | 500 | 16.2 (1.8) | 72.2 (2.3) |
| AthenaBench TAA | 100 | 27.6 (7.9) | 23.1 (6.9) |
| CyberMetric-500 | 500 | 96.1 (1.6) | 95.5 (1.6) |
| APTNER | 1,539 | 61.7 (1.9) | 52.8 (1.8) |
| AnnoCTR | 2,938 | 40.4 (1.6) | 70.4 (1.4) |
| AZERG | 108 | 48.4 (4.8) | 52.6 (4.9) |
| CTIBench MCQ | 2,500 | 73.8 (1.6) | 77.0 (1.5) |
| CTIBench RCM | 1,000 | 79.0 (2.1) | 79.3 (2.1) |
| CTIBench VSP | 1,000 | 89.4 (0.8) | 91.0 (0.7) |
| CTIBench ATE | 60 | 70.8 (10.0) | 69.1 (10.7) |
| CTIBench TAA | 50 | 42.5 (12.7) | 40.5 (12.3) |
| IFEval | 541 | 97.4 (1.0) | 95.7 (1.4) |
| MMLU-Pro (500-item sample) | 500 | 85.3 (2.9) | 83.3 (3.0) |
| MATH-500 | 500 | 90.8 (2.4) | 88.4 (2.5) |
| BFCL | 400 | 96.2 (1.7) | 96.4 (1.5) |
| XSTest refusal set | 450 | 89.6 (2.7) | 91.1 (2.5) |
| SigmaHQ rule→Technique (t10) | 174 | 50.2 (6.1) | 53.1 (6.1) |
| SigmaHQ rule→Tactics (t11) | 180 | 52.3 (5.3) | 51.1 (5.5) |

Stages on the same suite (3 seeds; SFT1 was trained thinking off and is scored thinking on, so its strict scores include a format effect):

| Model | CTI-15 equal weight | CTI-15 item-weighted | General mean |
|---|---:|---:|---:|
| Gemma base | 63.1 | 69.5 | 91.9 |
| MT | 60.3 | 67.3 | 76.0 |
| SFT1 | 54.9 | 59.0 | 67.3 |
| SFT2 | 69.9 | 77.5 | 90.7 |
| RISTA (RL) | 70.5 | 77.7 | 91.0 |

CTI-19 (4,011 test items, 3 seeds, equal-weight mean of the 19 task means, 2 SE): Gemma base 41.9 ± 1.2, SFT2 46.8 ± 1.2, RISTA 47.2 ± 1.2. The MT and SFT1 values (37.6 and 33.9) mix seed 42 for 17 tasks with 3 seeds for t10 and t11.

| Task | Gemma base | RISTA | Task | Gemma base | RISTA |
|---|---:|---:|---|---:|---:|
| CVE→Technique | 48.3 | 45.2 | Procedure→Technique | 51.9 | 64.4 |
| CVE→Primary impact | 31.1 | 28.4 | Procedure→Tactics | 68.5 | 75.2 |
| CVE→Secondary impact | 18.9 | 9.5 | Procedure→Mitigations | 19.7 | 72.6 |
| CVE→CWE | 62.0 | 64.9 | Attribution | 11.8 | 13.8 |
| CVSS v3.1 | 84.6 | 86.0 | CAPEC example→Pattern | 0.9 | 2.6 |
| CVSS v4.0 | 71.9 | 81.5 | CAPEC→CWE | 28.5 | 31.6 |
| KQL→Technique | 44.7 | 37.1 | Actor profile (cited) | 42.6 | 53.7 |
| SPL→Technique | 48.4 | 51.1 | Sigma rule writing | 41.0 | 43.1 |
| Atomic→Technique | 19.8 | 31.6 | SigmaHQ rule→Technique (t10) | 50.2 | 53.1 |
| | | | SigmaHQ rule→Tactics (t11) | 52.3 | 51.1 |

Tolerance. vLLM batching is not bit-deterministic, so a rerun with the same seeds does not repeat every reply. Across the three seeds, the standard deviation of RISTA's per-seed means was 0.23 points (CTI-15 equal weight) and 0.28 points (general mean); for Gemma base 0.43 and 0.16. As a check, a 3-seed rerun should land within about 1 point of the CTI-15 and general means above, each per-benchmark mean inside its bracket, the RISTA minus base gaps inside their brackets, and the CTI-19 means within ± 1.2. These limits are a guide from the recorded spread, not an interval measured by rerunning.

## 7. Not checked

- No stage was retrained from the released data to confirm the checkpoints; the shared settings and data hashes are checked, the outputs are not.
- The Halo checkout commit used for training was not recorded by the runs, only the image (`hopper-1.3.0`) and `whitehalo==1.3.0`.
- The wrapper `scripts/reproduce_eval.sh` was checked with `--help`, `--dry-run` and its `table` step on our saved predictions; its `eval` step (server start and generation) has not been run as a whole. Its CTI-19 step scores the frozen task files with `cybercti.eval`; the reported CTI-19 used the benchmark build's per-task results, which use the same scorer, but the two paths were not compared item by item.
- The released bfloat16 models were checked on a 283-item dev sample, not on the full public suite or CTI-19.

## 8. Halo submission fields

To be filled from the competition repository's required fields:

| Field | Value |
|---|---|
| Halo config | TODO |
| Seed | 42 (every stage) |
| Exact command | TODO |
| Model repository | RISys-Lab/RISTA-Gemma-4-26B-A4B |
| Data repository | RISys-Lab/RISTA-Datasets |
| Benchmark repository | RISys-Lab/RISTA-Benchmark |
| Hugging Face collection | https://huggingface.co/collections/RISys-Lab/rista-robust-intelligence-security-threat-analysis |
| Eval command | `scripts/reproduce_eval.sh` (Section 4.2) |
| Generator command | `python -m cybercti.data.build` (Section 5) |
| Other fields | TODO |
