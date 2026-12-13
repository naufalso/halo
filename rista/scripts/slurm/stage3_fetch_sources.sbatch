#!/bin/bash
#SBATCH --job-name=cybercti-s3-fetch
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-8
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Stage 3 source fetch (CPU only, git and curl, no Python). One array task per source.
# Each source lands in data/raw/sources/<name>/ with a FETCH.txt recording the URL, the
# upstream commit (git sources), the UTC fetch time and the size. sources.yaml is updated
# afterwards by the integrator from these files, after each license is checked.
# Git sources whose rules need a creation date (Sentinel, Splunk, Atomic Red Team) keep
# full commit history with --filter=blob:none, so `git log --diff-filter=A` works on them.
# Usage: sbatch scripts/slurm/stage3_fetch_sources.sbatch   (or --array=<i> for one source)
set -euo pipefail
ROOT=$PROJECT_DIR/workspace/CyberCTI-stage3
MAIN=$PROJECT_DIR/workspace/CyberCTI
cd "$ROOT"
mkdir -p slurm_logs data/raw/sources

SRC="$ROOT/data/raw/sources"
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "host=$(hostname) task=$TASK start=$(date -u +%FT%TZ)"

record() {  # record <name> <url> [git dir]
    local name=$1 url=$2 gdir=${3:-}
    {
        echo "name: $name"
        echo "url: $url"
        echo "fetched_utc: $(date -u +%FT%TZ)"
        if [ -n "$gdir" ]; then
            echo "commit: $(git -C "$gdir" rev-parse HEAD)"
            echo "commit_date: $(git -C "$gdir" log -1 --format=%cI)"
        fi
        echo "size: $(du -sh "$SRC/$name" | cut -f1)"
    } > "$SRC/$name/FETCH.txt"
    cat "$SRC/$name/FETCH.txt"
}

sparse_clone() {  # sparse_clone <name> <url> <depth-or-full> <pattern>...
    local name=$1 url=$2 depth=$3; shift 3
    local dest="$SRC/$name/repo"
    rm -rf "$dest"; mkdir -p "$SRC/$name"
    local args=(--filter=blob:none --no-checkout)
    [ "$depth" != full ] && args+=(--depth "$depth")
    GIT_LFS_SKIP_SMUDGE=1 git clone "${args[@]}" "$url" "$dest"
    git -C "$dest" sparse-checkout set --no-cone "$@"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$dest" checkout
    record "$name" "$url" "$dest"
}

case "$TASK" in
0)  # Copy the catalogs and benchmarks the root checkout already verified (no network).
    mkdir -p data/raw data/processed
    rsync -a "$MAIN/data/raw/catalogs" "$MAIN/data/raw/benchmarks" data/raw/
    rsync -a "$MAIN/data/processed/benchmarks" data/processed/
    du -sh data/raw/catalogs data/raw/benchmarks data/processed/benchmarks
    ;;
1)  # NVD CVE JSON 2.0 yearly feeds plus their .meta files (sha256 inside).
    mkdir -p "$SRC/nvd"
    base=https://nvd.nist.gov/feeds/json/cve/2.0
    for y in $(seq 2002 "$(date -u +%Y)"); do
        for ext in json.gz meta; do
            curl -fsSL --retry 5 --retry-delay 10 -A "CyberCTI/0.1 (defensive research)" \
                -o "$SRC/nvd/nvdcve-2.0-$y.$ext" "$base/nvdcve-2.0-$y.$ext"
        done
        sleep 2
    done
    record nvd "$base/nvdcve-2.0-<year>.json.gz"
    ;;
2)  # CISA Known Exploited Vulnerabilities catalog (dateAdded dates KEV mappings).
    mkdir -p "$SRC/cisa_kev"
    url=https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json
    curl -fsSL --retry 5 -A "CyberCTI/0.1 (defensive research)" -o "$SRC/cisa_kev/known_exploited_vulnerabilities.json" "$url"
    record cisa_kev "$url"
    ;;
3)  # CTID Mappings Explorer (CVE/KEV to ATT&CK: exploitation, primary and secondary impact).
    sparse_clone ctid_mappings_explorer https://github.com/center-for-threat-informed-defense/mappings-explorer 1 \
        '/mappings/' '/LICENSE*' '/README*'
    ;;
4)  # CTID attack_to_cve (the original CVE to ATT&CK methodology and its mapped CVEs).
    sparse_clone ctid_attack_to_cve https://github.com/center-for-threat-informed-defense/attack_to_cve 1 '/*'
    ;;
5)  # Azure-Sentinel analytic rules (KQL). Full history for first-added dates.
    sparse_clone azure_sentinel https://github.com/Azure/Azure-Sentinel full \
        '/Detections/' '/Solutions/*/Analytic Rules/' '/LICENSE*'
    ;;
6)  # splunk/security_content detections (SPL). Full history for first-added dates.
    sparse_clone splunk_security_content https://github.com/splunk/security_content full \
        '/detections/' '/LICENSE*'
    ;;
7)  # Atomic Red Team atomics (input text only). Full history for first-added dates.
    sparse_clone atomic_red_team https://github.com/redcanaryco/atomic-red-team full \
        '/atomics/T*/T*.yaml' '/atomics/Indexes/' '/LICENSE*'
    ;;
8)  # splunk/attack_data dataset descriptors only; log files stay LFS pointers (t19 later).
    sparse_clone splunk_attack_data https://github.com/splunk/attack_data 1 \
        '/datasets/**/*.yml' '/LICENSE*' '/README*'
    ;;
*)  echo "unknown task $TASK"; exit 2 ;;
esac
echo "done task=$TASK end=$(date -u +%FT%TZ)"
