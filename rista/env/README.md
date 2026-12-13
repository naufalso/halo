# Environments

How the venvs are built and how jobs run on the university H200 Slurm cluster.

For every working install, record: venv name, Python, torch and CUDA build, package versions, and the Slurm command used to test it.

## HPC environment facts

Observed from `prod` Slurm job `1838313` (`<node>`), `sinfo`, and sibling workspace `../SecSight`:

- Partitions: `prod` (CPU, 192 CPUs, ~1.46 TB RAM, 3-day limit, 26 idle nodes observed on 2026-12-03), `gpu` (10 H200 nodes, 8 GPUs and 64 CPUs per node, ~1.9 TB RAM, 3-day limit; heavy queue at 94 jobs observed on 2026-12-03), and `interactive` (1 L40S GPU node).
- Modules: `module purge && module load intel_h200_gpu cuda/13.0 nvhpc/25.9` succeeds on `prod` and provides `nvcc` 13.0 (`V13.0.48`). `amd_9655_cpu` is also listed under `/apps/ku/modulefiles/metamodules`.
- Container runtimes: `/usr/bin/apptainer` and `/usr/bin/singularity` are installed, and `srun` supports `--container` and `--container-id`. `enroot` and `podman` are not installed.
- Outbound internet on `prod`: HTTP 200 to `https://huggingface.co`, `https://pypi.org`, and `https://openrouter.ai`. GPU jobs in `../SecSight` run with `HF_HUB_OFFLINE=1` after pre-downloading models on `prod` into `$PROJECT_DIR/hf_home`.
- Disk: `/dpc` has 5.0 PB free (13% used) and node-local `/tmp` has 751 GB free.
- GPU runtime cache notes (from `../SecSight/scripts/eval_all_vllm.sbatch`): put `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `VLLM_CACHE_ROOT`, and `HUMMING_CACHE_DIR` on node-local `${SLURM_TMPDIR:-/tmp}/...` because `/dpc` causes read-after-write cache failures. Set `VLLM_USE_FLASHINFER_SAMPLER=0` and `VLLM_WORKER_MULTIPROC_METHOD=spawn`. Bundled CUDA 13 is also available at `.venv-vllm/lib/python3.12/site-packages/nvidia/cu13`.
- Package manager: `uv 0.11.3` (`~/.local/bin/uv`).

## Installed venvs

### `.venv` (main stack for data, scoring, eval client, and tests)

- Python: `3.12.13`
- Torch and CUDA build: `torch==2.9.1+cu130` (CUDA `13.0`), `torchvision==0.24.1+cu130`, `triton==3.5.1`
- Key packages: `datasets==5.2.0`, `huggingface-hub==2.5.0`, `openai==3.63.0`, `pydantic==2.14.4`, `PyYAML==6.0.4`, `pyarrow==26.0.1`, `numpy==2.5.4`, `scipy==1.18.1`, `pytest==9.2.0`, `ruff==0.17.6`, `cybercti==0.0.0` (editable), `langdetect==1.0.9` and `six==1.17.0` (added 2026-12-04 for the IFEval language check), `regex==2026.12.2` (added 2026-12-04 for the t19 Sigma regex match timeout)
- langdetect install and test command: `srun --account=$SLURM_ACCOUNT --partition=prod --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:15:00 bash -c '... uv pip install --python $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python "langdetect==1.0.9" && pytest -q tests/ && ruff check src scripts tests'` on `<node>`; import check and 61 tests passed.
- regex install command: `srun --account=$SLURM_ACCOUNT --partition=prod --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:15:00 bash -c 'export UV_CACHE_DIR=$PROJECT_DIR/workspace/CyberCTI/.cache/uv && uv pip install --python $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python regex'` on `<node>`; resolved to 2026.12.2, then pinned in `pyproject.toml`. Tested with `srun --account=$SLURM_ACCOUNT --partition=prod --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:10:00 bash -c 'cd <worktree> && PYTHONPATH=$PWD/src $PROJECT_DIR/workspace/CyberCTI/.venv/bin/pytest -q tests/ && $PROJECT_DIR/workspace/CyberCTI/.venv/bin/ruff check src scripts tests'` on `<node>`; 74 tests passed (76 after Step 15).
- Disk size: `4.9G`
- Slurm build and test command: `sbatch --wait scripts/slurm/setup_venv.sbatch` (`--account=$SLURM_ACCOUNT --partition=prod --cpus-per-task=8 --mem=32G --time=01:00:00`, job `1838313`). CPU import and `pytest --version` passed; GPU CUDA smoke test is pending an available H200 slot.

### `.venv-vllm` (vLLM serving for Stage 2 and Stage 6 evaluation)

- Python: `3.12.13`
- Torch and CUDA build: `torch==2.13.0+cu130` (CUDA `13.0`), `torchvision==0.28.0`, `triton==3.7.1`
- Key packages: `vllm==0.32.0`, `transformers==5.25.1`, `flashinfer-python==0.7.0.post1`, `huggingface-hub==2.5.0`, `openai==3.63.0`, `pydantic==2.14.4`, `PyYAML==6.0.4`, `pyarrow==26.0.1`, `numpy==2.5.5`, `cybercti==0.0.0` (editable, `--no-deps`)
- Bundled CUDA 13 directory: `.venv-vllm/lib/python3.12/site-packages/nvidia/cu13`
- Disk size: `8.1G`
- Slurm build and test command: `sbatch --wait scripts/slurm/setup_venv.sbatch` (job `1838313`). CPU import check passed; GPU vLLM smoke test is pending an available H200 slot.

## Planned venvs (not yet built)

- `.venv-axolotl`: Axolotl training engine (to be proposed before Stage 5).
- `.venv-unsloth`: Unsloth training engine (to be proposed before Stage 5).
