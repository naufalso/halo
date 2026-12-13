# Agent Instructions

CRITICAL HPC RULE: THIS WORKSPACE IS ON A SHARED SLURM HPC LOGIN NODE.
NEVER RUN ANY JOBS, PYTHON SCRIPTS, SMOKE TESTS, BENCHMARKS, MODEL INFERENCE,
OR DATA PROCESSING DIRECTLY ON THE LOGIN NODE! ALL TESTS AND JOBS MUST BE
SUBMITTED EXCLUSIVELY VIA SLURM:
- USE `--partition=prod` FOR CPU-ONLY JOBS AND TESTS.
- USE `--partition=gpu` FOR GPU JOBS AND INFERENCE.
VIOLATING THIS WILL RESULT IN IMMEDIATE HPC ACCOUNT REVOCATION.


## Required Shell Setup

- At the start of every task and every new shell, change to the repository root
  and run `source .env` before any project command. This purges the inherited
  module state, loads `intel_h200_gpu`, CUDA 13.0, and NVHPC, and exports the
  project environment variables. Do not print `.env` because it contains a
  Hugging Face token.
- The shared cache paths currently exported by `.env` may not be writable from
  every agent sandbox. After sourcing `.env`, keep writable runtime caches in
  the repository when necessary:
  `XDG_CACHE_HOME=$PWD/.cache`, `UV_CACHE_DIR=$PWD/.cache/uv`,
  `HF_HOME=$PWD/.cache/huggingface`,
  `TRITON_CACHE_DIR=$PWD/.cache/triton/autotune`,
  `TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/torchinductor`, and
  `TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions`.
- Activate `.venv` before running Python scripts or Python-based CLIs. Create it
  with Python 3.12 if it does not exist.
- The supported GPU stack for this checkout is PyTorch 2.9.1 with CUDA 13.0
  (`torch==2.9.1`, `torchvision==0.24.1`, cu130).

## SLURM Usage

- Use `sbatch` for long-running or computation-heavy training, evaluation, data
  processing, model inference, and dataset-building jobs.
- Use `srun` for interactive compute work, GPU smoke tests, or short commands
  that still need allocated SLURM resources.
- The Slurm account comes from `.env` (`SLURM_ACCOUNT`, `SBATCH_ACCOUNT`,
  `SALLOC_ACCOUNT`; see `.env.example`). Do not hardcode it in scripts or
  commands. GPU jobs use `--partition=gpu`; CPU-only jobs should prefer
  `--partition=prod`, which has more free CPU capacity.
- Request only the GPUs the command needs. **GPU jobs must request no more than
  8 CPUs per GPU; this is a strict hard limit, not a default or a suggestion.**
  This applies equally to packed multi-process jobs: one H200 shared by several
  processes still requests at most 8 total CPUs, and the child processes must
  collectively stay within that allocation. Do not request extra CPUs to
  increase throughput, even when H200 VRAM is underutilized. One H200 node has
  64 CPUs and 8 GPUs, so a 4-GPU job uses at most 32 CPUs and an 8-GPU job uses
  at most 64 CPUs.
- Inspect the existing scripts in `scripts/` before creating launch commands.
  Match the nearest script's environment, arguments, and output conventions.
- Create `slurm_logs/` before submitting a job if it does not exist.
- Submit one training job per model/seed for the full requested epoch horizon.
  Keep periodic validation inside the same allocation. Do not split training
  into dependent epoch jobs unless the user explicitly requests that layout.
  Respect the partition wall-time limit and disclose when the full run may
  exceed it; do not create continuation jobs automatically.

## Safe Login-Node Work (STRICTLY RESTRICTED)

- **DO NOT RUN ANY PYTHON WORKLOADS, MODEL LOADS, SMOKE TESTS, OR EVALUATIONS ON THE LOGIN NODE.**
- ONLY PASSIVE FILE VIEWING, EDITING, GIT COMMANDS, AND SLURM JOB SUBMISSIONS (`sbatch` / `srun` / `squeue`) ARE ALLOWED ON THE LOGIN NODE.
- EVERY PYTHON SCRIPT, SANITY TEST, AND SMOKE TEST MUST BE SUBMITTED TO SLURM:
  - CPU tests / data processing -> `srun --partition=prod ...` or `sbatch`
  - GPU tests / model inference -> `srun --partition=gpu --gres=gpu:1 ...` or `sbatch`
- ALWAYS EXPLAIN THE INTENDED `srun` OR `sbatch` COMMAND BEFORE SUBMITTING.

# Project Rules: CyberCTI / RISTA

Read docs/00_overview.md first, then the doc for the stage you are working on.
The HPC rules above always apply. Nothing in this section allows running work
on the login node.

## Human in the loop
1. Work one step at a time. Before changing files or running anything, write a short plan: what you will do, which files change, the exact srun or sbatch command (account, partition, GPUs, CPUs, wall time), what result to expect, and the cost (GPU hours, API spend, download size). Then wait for approval.
2. Always ask before: installing packages, creating or changing a virtual environment, downloading data or models, submitting or cancelling Slurm jobs, calling any paid API, deleting files, committing, pushing, or changing anything in docs/ other than worklog.md and your stage status file.
3. After each step, report what changed and what you measured. Add a dated entry to docs/worklog.md and update the stage file in docs/stages/.
4. If a result looks surprising or too good, stop and show the evidence (sample outputs, counts) before going on.
5. Propose changes to shared interfaces (item schema, task registry, scorer signature, eval command) in docs/decisions.md and wait for a decision.

## Environments
- The main `.venv` follows the stack in the HPC rules above (Python 3.12, torch 2.9.1, cu130) and is used for data, scoring and eval.
- Training engines get their own venvs (`.venv-axolotl`, `.venv-unsloth`) because their pinned dependencies may clash with the main one. Propose each one with its exact versions and wait for approval.
- Record every working install in env/README.md: venv name, Python, torch and CUDA build, package versions, and the Slurm command used to test it.

## Hard rules
- Never train on a test-only source (docs/06). Run deduplication before any dataset is frozen. Never copy Minerva's data.
- Secrets only in .env. Never print, log or commit keys. Never echo environment variables that may hold tokens.
- Every script takes a seed. Every dataset and result records the git commit, config and model IDs that made it.
- Report correct/total, parse failures, our score and Minerva's score. Never round in our favour. Report scorer loopholes; do not exploit them.
- Defensive scope only: public data, publicly attributed groups, no exploit code or malware.
- No file over 10 MB in git; no symlinks, submodules or nested .git.
- Do not delete coding-agent session logs (for Claude Code, do not set cleanupPeriodDays to 0). They become part of the Halo submission after a secret scan.
- The repo stays private until publication clearance and the Halo release.

## Writing style for docs and reports
Plain sentences. No em dashes, no filler, no hype. Never write anything addressed to reviewers or judges.
