# 05 Compute and environment

## Where things run

Development runs on the university H200 Slurm cluster. Compute nodes cannot run Docker. The submitted model must be trained with Halo, so the final run (Tue Dec 8) happens on a Docker-capable platform: Modal or Hugging Face Jobs (H200 available on both), paid with competition credits.

## HPC facts (from the lab AGENTS.md)

Account `$SLURM_ACCOUNT`. Partition `gpu` for GPU work, `prod` for CPU-only work. One H200 node has 8 GPUs and 64 CPUs; GPU jobs may request at most 8 CPUs per GPU (hard limit). `source .env` loads the `intel_h200_gpu`, CUDA 13.0 and NVHPC modules and the project variables. Main stack: Python 3.12, torch 2.9.1 with cu130. Runtime caches live under `.cache/` in the repo. Nothing runs on the login node: every Python command, test, eval or data job goes through `srun` or `sbatch`, with Slurm output in `slurm_logs/`. One training job per model and seed, with validation inside the same allocation; say so when a run may exceed the partition wall time.

Planning notes for this setup:

- vLLM for evaluation must match torch 2.9.1 and CUDA 13.0, or live in its own venv. Check the vLLM release notes before proposing a version.
- Pass 1 of stage 2 serves each candidate with vLLM inside one Slurm GPU job. A 20B to 35B MoE in bf16 fits on one or two H200s; request GPUs to match and keep CPUs at 8 per GPU or fewer.
- Data and scoring jobs are CPU-only and go to `prod`. Keep worker counts within the CPUs requested.

## Halo on the HPC: not with uv

Halo's installation docs state that the training stack exists only inside its Docker or rootless Podman image, that it must not be pip-installed on the host because the compiled kernels exist only in the image, and that a build outside the image is unsupported. `pip install whitehalo` installs only a CLI that checks the machine and launches containers. The clusters page says building from source on a bare node is not supported; on Slurm, launch one `torchrun` per node (`--ntasks-per-node=1`, node rank from `$SLURM_NODEID`). Image stack: PyTorch 2.11 with CUDA 13, Flash Attention 3 and 2 on `halo:hopper`, vLLM 0.32.0 rollout image; host driver R580 or newer; x86_64.

## One untested option: a container runtime the HPC already has

If the cluster offers Apptainer/Singularity, enroot/pyxis or rootless Podman, the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) might run there. Halo's docs do not mention Apptainer or enroot, so this is unsupported. SFT is the likeliest to work; GRPO also needs the vLLM image as a second container with NCCL weight sync over the host network. Timebox: 2 hours. If it fails, drop it.

Checks to run on the HPC first (with approval; each one through `srun` on the right partition, never on the login node):

- `nvidia-smi` on a GPU node: driver version. The CUDA 13.0 module suggests a driver of R580 or newer, which the Halo image needs; confirm it.
- `which apptainer singularity enroot podman` and `srun --help | grep -i container` (pyxis).
- Outbound internet from compute nodes (Hugging Face, PyPI, API endpoints).
- Scratch path and quota, partition wall-time limits (`sinfo`), queue wait for 1 and 8 GPUs.

## Proof-of-concept stack in uv venvs

Both options below install with pip or uv and run without containers. Use separate venvs per engine (`.venv-axolotl`, `.venv-unsloth`) to avoid clashes with the main `.venv`. Each engine may pin a different torch build than 2.9.1; check that it has a cu130 build or works with the CUDA 13.0 module before installing. Installs run inside a Slurm job if they compile anything. Pin versions in `env/` lock files.

| | Axolotl | Unsloth |
| --- | --- | --- |
| Base models | GPT-OSS; Gemma 4 since v0.16.1 (26B-A4B QLoRA example) | gpt-oss-20b including GRPO; Gemma 4 26B-A4B including RL (LoRA needs more than 40 GB) |
| Multi-GPU | Yes (FSDP2, DeepSpeed); MoE expert LoRA kernels | Mainly single GPU |
| GRPO | Through TRL with a vLLM server; async GRPO since v0.16.0 | Through TRL; for gpt-oss RL its docs say vLLM is not used and generation runs around 21 tokens/s, so rollouts are slow |
| Continued pretraining | Completion-style datasets | Supported |
| Use for | Main PoC runs on 8×H200 | Quick single-GPU checks |

Plan: Axolotl as the main PoC engine; Unsloth for quick single-GPU trials. Halo is also built on Transformers and TRL, so settings transfer.

## Keep the code engine-agnostic

Rewards live in `cybercti.scoring` as `score(item, completion) -> ScoreResult`. Thin adapters in `cybercti.adapters` wrap them as a TRL reward function (for Axolotl and Unsloth) and as a single-turn Halo `EnvironmentBase` (for the final run). Data stays in the Halo item format and adapters convert it. What carries over to Halo: data, rewards, and hyperparameters (learning rate, KL beta, group size, length limits). Expect some retuning in Halo, so run a small Halo smoke job on Modal or HF Jobs by Sat Dec 5, not on Tuesday. Keep the LoRA vs full fine-tune choice the same in the PoC and the final run.
