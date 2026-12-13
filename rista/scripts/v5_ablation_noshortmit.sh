#!/usr/bin/env bash
# Builds the SFT v5 ablation file (no short mitigation rows) as it was built on Dec 11:
# the v5 main file without the three short-explanation mitigation sources.
set -euo pipefail
V=outputs/scaleup/sft_stage2/final/cti_traces_v5
grep -v '"source": "template_attack_table_17_1"\|"source": "template_gold_t14_extra"\|"source": "teacher_v5_fast_rewrite"' \
  "$V/sft_train.jsonl" > "$V/sft_train_noshortmit.jsonl"
wc -l < "$V/sft_train_noshortmit.jsonl"   # 79,968 rows on Dec 11
