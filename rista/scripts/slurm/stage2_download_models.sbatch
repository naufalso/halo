#!/bin/bash
#SBATCH --job-name=cybercti-s2-dl
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 2 Pass 1: Download the 6 missing candidate model weights into $PROJECT_DIR/hf_home
# at the pinned revisions in configs/models.yaml, and verify Gemma 4 12B plus all downloaded
# snapshot sizes.
# Usage: sbatch scripts/slurm/stage2_download_models.sbatch  (env overrides: SEED, CONFIG, ONLY_MODELS)
set -euo pipefail

cd $PROJECT_DIR/workspace/CyberCTI
mkdir -p slurm_logs outputs/stage2/pass1

SEED=${SEED:-42}
CONFIG=${CONFIG:-configs/models.yaml}
ONLY_MODELS=${ONLY_MODELS:-}
MAIN_VENV=$PROJECT_DIR/workspace/CyberCTI/.venv
HF_BIN="$MAIN_VENV/bin/hf"
PY_BIN="$MAIN_VENV/bin/python"

export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_HUB_DISABLE_XET=1
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE || true

HF_TRANSFER_ENABLED=0
if "$PY_BIN" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('hf_transfer') else 1)"; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    HF_TRANSFER_ENABLED=1
else
    unset HF_HUB_ENABLE_HF_TRANSFER || true
fi

GIT_COMMIT=$(git rev-parse --short HEAD)
GIT_DIRTY=$(git status --porcelain | wc -l)
echo "host=$(hostname) job_id=${SLURM_JOB_ID:-local} commit=$GIT_COMMIT dirty=$GIT_DIRTY"
echo "seed=$SEED config=$CONFIG only_models=${ONLY_MODELS:-ALL} hf_home=$HF_HOME hf_transfer_enabled=$HF_TRANSFER_ENABLED hf_disable_xet=$HF_HUB_DISABLE_XET"

if [ ! -f "$HF_TOKEN_PATH" ]; then
    echo "WARNING: HF token file not found at $HF_TOKEN_PATH"
fi

mapfile -t CANDIDATES < <("$PY_BIN" - "$CONFIG" "$ONLY_MODELS" <<'PY'
import re
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as f:
    candidates = yaml.safe_load(f)["candidates"]

raw_filter = sys.argv[2]
wanted = {tok.strip().lower() for tok in re.split(r"[,|;:]", raw_filter) if tok.strip()}
if wanted:
    candidates = [
        c for c in candidates
        if (
            re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-") in wanted
            or c["name"].lower() in wanted
            or c["hf_id"].lower() in wanted
        )
    ]
    if not candidates:
        raise SystemExit(f"No candidates matched ONLY_MODELS={raw_filter!r}")

for c in candidates:
    print(f"{c['name']}\t{c['hf_id']}\t{c['revision']}\t{c['model_type']}\t{c['download_gb']}")
PY
)

for row in "${CANDIDATES[@]}"; do
    IFS=$'\t' read -r NAME HF_ID REV MODEL_TYPE DOWNLOAD_GB <<< "$row"
    REPO_CACHE_NAME="models--${HF_ID//\//--}"
    SNAP_DIR="$HF_HOME/hub/$REPO_CACHE_NAME/snapshots/$REV"

    echo "=== [$NAME] hf_id=$HF_ID rev=$REV model_type=$MODEL_TYPE download_gb=$DOWNLOAD_GB ==="

    if [ "$DOWNLOAD_GB" = "0" ]; then
        echo "Skipping download for $NAME (expected already in cache at $SNAP_DIR); verifying snapshot..."
        if [ ! -d "$SNAP_DIR" ]; then
            echo "ERROR: Expected cached snapshot directory missing: $SNAP_DIR"
            exit 1
        fi
        if [ ! -e "$SNAP_DIR/config.json" ]; then
            echo "ERROR: Missing config.json in cached snapshot: $SNAP_DIR"
            exit 1
        fi
        shopt -s nullglob
        SAFETENSORS_FILES=("$SNAP_DIR"/*.safetensors)
        shopt -u nullglob
        if [ "${#SAFETENSORS_FILES[@]}" -eq 0 ]; then
            echo "ERROR: No .safetensors files in cached snapshot: $SNAP_DIR"
            exit 1
        fi
        echo "Verified cached snapshot: $SNAP_DIR (${#SAFETENSORS_FILES[@]} safetensors file(s))"
        continue
    fi

    if [ "$MODEL_TYPE" = "mistral3" ]; then
        "$HF_BIN" download "$HF_ID" --revision "$REV" \
            --include "consolidated*.safetensors" \
            --include "consolidated.safetensors.index.json" \
            --include "params.json" \
            --include "tekken.json" \
            --include "config.json" \
            --include "generation_config.json" \
            --include "tokenizer*" \
            --include "*.jinja" \
            --include "chat_template*" \
            --include "*processor_config.json" \
            --include "special_tokens_map.json" \
            --include "added_tokens.json" \
            --include "SYSTEM_PROMPT.txt" \
            --exclude "*/*" \
            --exclude "model-*.safetensors" \
            --exclude "model.safetensors*"
    else
        "$HF_BIN" download "$HF_ID" --revision "$REV" \
            --include "*.safetensors" \
            --include "*.safetensors.index.json" \
            --include "config.json" \
            --include "generation_config.json" \
            --include "tokenizer*" \
            --include "*.jinja" \
            --include "chat_template*" \
            --include "*processor_config.json" \
            --include "special_tokens_map.json" \
            --include "added_tokens.json" \
            --include "vocab*" \
            --include "merges.txt" \
            --include "*.tiktoken" \
            --exclude "*/*"
    fi
done

MANIFEST_OUT="outputs/stage2/pass1/download_manifest_${SLURM_JOB_ID:-local}.json"
"$PY_BIN" - "$CONFIG" "$HF_HOME" "$MANIFEST_OUT" "$SEED" "$GIT_COMMIT" "$GIT_DIRTY" "$ONLY_MODELS" <<'PY'
import json
import re
import sys
from pathlib import Path
import yaml

config_path = Path(sys.argv[1])
hf_home = Path(sys.argv[2])
manifest_out = Path(sys.argv[3])
seed = int(sys.argv[4])
git_commit = sys.argv[5]
git_dirty = int(sys.argv[6])
raw_filter = sys.argv[7]

with config_path.open(encoding="utf-8") as f:
    candidates = yaml.safe_load(f)["candidates"]

wanted = {tok.strip().lower() for tok in re.split(r"[,|;:]", raw_filter) if tok.strip()}
if wanted:
    candidates = [
        c for c in candidates
        if (
            re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-") in wanted
            or c["name"].lower() in wanted
            or c["hf_id"].lower() in wanted
        )
    ]
    if not candidates:
        raise SystemExit(f"No candidates matched ONLY_MODELS={raw_filter!r}")

results = []
all_ok = True

header = (
    f"{'name':<34} {'expected_gb':>11} {'actual_gb':>10} {'actual_gib':>10} "
    f"{'shards':>6} {'subdirs':>7} {'status':<10}"
)
print("\n== Snapshot verification ==")
print(header)
print("-" * len(header))

for c in candidates:
    name = c["name"]
    hf_id = c["hf_id"]
    rev = c["revision"]
    model_type = c["model_type"]
    expected_gb = float(c["download_gb"])

    repo_dir = "models--" + hf_id.replace("/", "--")
    snap_dir = hf_home / "hub" / repo_dir / "snapshots" / rev

    errors = []
    n_shards = 0
    subdirs = []
    total_bytes = 0

    if not snap_dir.is_dir():
        errors.append("missing_snapshot_dir")
    else:
        entries = list(snap_dir.iterdir())
        subdirs = [p.name for p in entries if p.is_dir()]
        if subdirs:
            errors.append(f"unexpected_subdirs:{','.join(sorted(subdirs))}")
        if not (snap_dir / "config.json").exists():
            errors.append("missing_config.json")

        safetensors = sorted(
            p for p in entries if p.is_file() and p.name.endswith(".safetensors")
        )
        n_shards = len(safetensors)
        if n_shards == 0:
            errors.append("no_safetensors")
        else:
            total_bytes = sum(p.stat().st_size for p in safetensors)

        if model_type == "mistral3":
            for req in ("params.json", "tekken.json"):
                if not (snap_dir / req).exists():
                    errors.append(f"missing_{req}")
            consolidated = [p for p in safetensors if p.name.startswith("consolidated")]
            sharded_hf = [p for p in safetensors if p.name.startswith("model-")]
            if not consolidated:
                errors.append("missing_consolidated_safetensors")
            if sharded_hf:
                errors.append(f"unexpected_hf_shards:{len(sharded_hf)}")

    actual_gb = total_bytes / 1e9
    actual_gib = total_bytes / (1024**3)

    if expected_gb > 0:
        if actual_gb < 0.80 * expected_gb or actual_gb > 1.25 * expected_gb:
            errors.append(
                f"size_mismatch(actual={actual_gb:.2f}GB,expected={expected_gb:.2f}GB)"
            )
    else:
        if actual_gb < 15.0:
            errors.append(f"cached_size_too_small(actual={actual_gb:.2f}GB)")

    status = "OK" if not errors else "FAIL"
    if errors:
        all_ok = False

    print(
        f"{name:<34} {expected_gb:>11.1f} {actual_gb:>10.2f} {actual_gib:>10.2f} "
        f"{n_shards:>6} {len(subdirs):>7} {status:<10}"
    )
    if errors:
        print(f"  -> errors for {name}: {'; '.join(errors)}")

    results.append(
        {
            "name": name,
            "hf_id": hf_id,
            "revision": rev,
            "model_type": model_type,
            "expected_download_gb": expected_gb,
            "snapshot_dir": str(snap_dir),
            "safetensors_count": n_shards,
            "total_weight_bytes": total_bytes,
            "actual_gb": round(actual_gb, 4),
            "actual_gib": round(actual_gib, 4),
            "subdirs": sorted(subdirs),
            "status": status,
            "errors": errors,
        }
    )

manifest = {
    "git_commit": git_commit,
    "git_dirty": git_dirty,
    "seed": seed,
    "config": str(config_path),
    "only_models": raw_filter or "ALL",
    "hf_home": str(hf_home),
    "all_ok": all_ok,
    "models": results,
}
manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"\nWrote manifest: {manifest_out}")

if not all_ok:
    sys.exit(1)
PY
