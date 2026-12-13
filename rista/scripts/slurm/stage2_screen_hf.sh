#!/bin/bash
# Stage 2 Pass 1 screen: the 5 hosted candidates on HF Inference, actor suite, seed 42, one run each.
# Sampling is each model's `sampling` in configs/models.yaml (min_p 0.0 dropped for Qwen3.6: its
# provider does not accept min_p, and 0.0 is a no-op). Thinking is set through the router's
# `reasoning` field: always on for gpt-oss and Muse (effort medium), enabled for the others.
# Submits one prod CPU job per model with scripts/slurm/stage2_smoke_openrouter.sbatch.
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
export BASE_URL=https://router.huggingface.co/v1 KEY_ENV=HF_TOKEN SEEDS=42 RUNS=run_a \
    CONCURRENCY=64 MAX_TOKENS=8192 OUT_ROOT=outputs/stage2/pass1_screen
submit() {
    MODEL=$1 TEMPERATURE=$2 EXTRA_BODY=$3 sbatch --job-name="cybercti-s2-screen-$4" \
        ${SCREEN_DEPENDENCY:+--dependency=$SCREEN_DEPENDENCY} scripts/slurm/stage2_smoke_openrouter.sbatch
}
submit openai/gpt-oss-20b:coreweave 1.0 \
    '{"top_p": 1.0, "reasoning": {"effort": "medium"}}' gptoss
submit google/gemma-4-26B-A4B-it:coreweave 1.0 \
    '{"top_p": 0.95, "top_k": 64, "reasoning": {"enabled": true}}' gemma26b
submit Qwen/Qwen3.6-35B-A3B:coreweave 1.0 \
    '{"top_p": 0.95, "top_k": 20, "presence_penalty": 1.5, "reasoning": {"enabled": true}}' qwen36
submit meta-models/Muse-Glimmer-30B:deepinfra 1.0 \
    '{"top_p": 0.95, "top_k": 64, "reasoning": {"effort": "medium"}}' muse
submit nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:deepinfra 1.0 \
    '{"top_p": 0.95, "reasoning": {"enabled": true}}' nemotron
