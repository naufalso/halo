#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-prepare
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 RL (worker L), CPU only:
#   1. apptainer pull of Halo's vLLM rollout image (public.ecr.aws/whitecircle/halo:vllm-0.32.0) to a SIF on shared storage,
#      skipped if present. The online GRPO trainer refuses a rollout server off this image.
#   2. Probe of the trainer image: versions, TRL's reward-function call (which kwargs a reward function gets),
#      and an import of our scorer (src/cybercti) inside the image.
#   3. Probe of the vLLM image: vLLM version and the Halo identity patch file.
# Usage (from this worktree's root): sbatch scripts/slurm/stage5_rl_prepare.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_rl_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
OUT=$RL_OUT/probe
mkdir -p "$OUT"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD)"
apptainer --version

# 1. vLLM image
if [ ! -s "$VLLM_SIF" ]; then
    export APPTAINER_TMPDIR="$JOBCACHE/apptainer_tmp" APPTAINER_CACHEDIR="$JOBCACHE/apptainer_cache"
    mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
    t0=$(date +%s)
    apptainer pull "$VLLM_SIF.partial" "$VLLM_IMAGE"
    mv "$VLLM_SIF.partial" "$VLLM_SIF"
    echo "[pull] $(( $(date +%s) - t0 ))s"
fi
ls -la "$VLLM_SIF"
sha256sum "$VLLM_SIF" | tee "$OUT/vllm_sif.sha256"

# 2. Trainer image probe
halo_exec python - <<'EOF' > "$OUT/trainer_probe.txt" 2>&1 || echo "trainer probe exit $?"
import inspect, importlib
import torch, transformers, trl, pydantic, yaml, regex
print("torch", torch.__version__, "transformers", transformers.__version__, "trl", trl.__version__,
      "pydantic", pydantic.__version__, "yaml", yaml.__version__, "regex", regex.__version__)
from trl import GRPOTrainer
for name in ("_calculate_rewards",):
    fn = getattr(GRPOTrainer, name, None)
    print(f"===== GRPOTrainer.{name} =====")
    print(inspect.getsource(fn) if fn else "MISSING")
src = inspect.getsource(GRPOTrainer._generate_and_score_completions)
print("===== _generate_and_score_completions: lines naming decode / completion_ids / rewards =====")
for i, line in enumerate(src.splitlines()):
    if any(k in line for k in ("decode", "completion_ids_list", "_calculate_rewards", "is_conversational", "completions_text", "completions =")):
        print(i, line)
import cybercti.scoring as sc, cybercti.data.stage4 as s4
print("cybercti.scoring imported from", sc.__file__)
from cybercti.catalogs import CatalogBundle
b = CatalogBundle.load_default("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
print("catalogs loaded:", type(b).__name__)
EOF
cat "$OUT/trainer_probe.txt" | head -150

# 3. vLLM image probe
vllm_exec python3 -c "import vllm, transformers, sys; print('vllm', vllm.__version__, 'transformers', transformers.__version__, sys.version.split()[0])" \
    > "$OUT/vllm_probe.txt" 2>&1 || echo "vllm probe exit $?"
vllm_exec bash -c 'ls /opt/vllm_patches; echo PYTHONPATH=$PYTHONPATH VLLM_USE_V2_MODEL_RUNNER=$VLLM_USE_V2_MODEL_RUNNER' >> "$OUT/vllm_probe.txt" 2>&1 || true
cat "$OUT/vllm_probe.txt"
echo done
