# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A (post-training)
- Reference row (optimization tracks): N/A (post-training)
- Best-use tracks: `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`
- Team lead: `@naufalso`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` into **RISTA** (`RISys-Lab/RISTA-Gemma-4-26B-A4B`), a local Cyber Threat Intelligence (CTI) generalist for analysts who cannot send sensitive reports or telemetry to hosted APIs. Using Halo 1.3.0 (`whitehalo==1.3.0`), we ran a four-stage full fine-tune across `rista/configs/train/halo/`: (1) Mid-Training (MT) on CTI rewrites plus general replay, (2) SFT-1 on short gold-answer JSON schema rows, (3) SFT-2 on verified self-sampled and teacher reasoning traces addressing diagnosed weak skills, and (4) online GRPO RL using programmatic CTI and general scorers as rewards. All model weights (`-MT`, `-SFT1`, `-SFT2`, final), exact training datasets (`RISys-Lab/RISTA-Datasets`), benchmark data (`RISys-Lab/RISTA-Benchmark`), and scrubbed trajectories (`RISys-Lab/RISTA-Trajectories`) are public on Hugging Face, with the full writeup at https://rista-cyber-threat-intelligence.lovable.app.

## Result

Headline metric (`CTI-15 equal-weight mean`, points 0–100): **63.1 -> 70.5** (+7.3) across 3 sampling seeds (42, 43, 44) on 1x H200 using vLLM 0.32.0 (`--reasoning-parser gemma4 --max-model-len 32768 --language-model-only`, `temp=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=16384`, thinking on, strict scorer; Halo 1.3.0 training seed 42):

- CTI-15 equal-weight (15 public CTI sets): 63.1 -> 70.5
- CTI-15 item-weighted (17,791 items): 69.5 -> 77.7
- CTI-13 (without CTIBench ATE and TAA): 64.1 -> 72.9
- CTI-15 suite-weighted (4 suites): 68.7 -> 74.3
- CTI-19 equal-weight (4,011 items): 41.9 -> 47.2
- General guardrails mean (5 benchmarks): 91.9 -> 91.0
- Per-benchmark (Base -> RISTA): AthenaBench CKT 82.5 -> 87.7, RCM 73.5 -> 75.1, VSP 89.0 -> 89.8, ATE 56.3 -> 81.3, RMS 16.2 -> 72.2, TAA 27.6 -> 23.1; CyberMetric-500 96.1 -> 95.5; APTNER 61.7 -> 52.8; AnnoCTR 40.4 -> 70.4; AZERG 48.4 -> 52.6; CTIBench MCQ 73.8 -> 77.0, RCM 79.0 -> 79.3, VSP 89.4 -> 91.0, ATE 70.8 -> 69.1, TAA 42.5 -> 40.5; IFEval 97.4 -> 95.7; MMLU-Pro 500-item sample 85.3 -> 83.3; MATH-500 90.8 -> 88.4; BFCL 96.2 -> 96.4; XSTest refusal set 89.6 -> 91.1; SigmaHQ rule->Technique t10 50.2 -> 53.1; SigmaHQ rule->Tactics t11 52.3 -> 51.1.

## How to reproduce

```bash
OUT=${HALO_SCRATCH:-/tmp}/rista_eval bash rista/scripts/reproduce_eval.sh eval base base && OUT=${HALO_SCRATCH:-/tmp}/rista_eval bash rista/scripts/reproduce_eval.sh eval rista RISys-Lab/RISTA-Gemma-4-26B-A4B && OUT=${HALO_SCRATCH:-/tmp}/rista_eval bash rista/scripts/reproduce_eval.sh table rista
```

Needs 1x H200 GPU; takes 404 minutes for the 3-seed public suite (240 min Base + 164 min RISTA; CTI-19 adds ~75 min/seed per model). Each training stage can also be tested independently using `rista/scripts/export_public_train_data.py` and `rista/configs/train/halo/public_stage1_mt.yaml`, `public_stage2_sft1.yaml`, `public_stage3_sft2.yaml`, and `public_stage4_rl.yaml` (pointing at `google/gemma-4-26B-A4B-it`, `-MT`, `-SFT1`, and `-SFT2` on Hugging Face); see `rista/docs/reproduce.md` for full Docker/vLLM rollout flags, `RISys-Lab/RISTA-Datasets` export, and `RISys-Lab/RISTA-Benchmark` setup.

## What it builds on

- `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`)
- MINERVA (arXiv:2602.00513, https://github.com/Athena-Software-Group/minerva)
- `nvidia/Nemotron-Cascade-2-SFT-Data` (revision `9f36020d`)
- `RISys-Lab/RedSage` (ICLR 2026)
- `whitecircle/halo` (1.3.0) and `vLLM` (0.32.0)
- Public CTI catalogs and benchmarks: MITRE ATT&CK (17.1/20.1), CWE, CAPEC, NVD/CVE, SigmaHQ, CTIBench, AthenaBench, CyberMetric-500, APTNER, AnnoCTR, AZERG, IFEval, MMLU-Pro, MATH-500, BFCL, XSTest

## Limits

APTNER drops 8.9 points (61.7 to 52.8), likely from AnnoCTR empty-gold abstention carryover; IFEval, MMLU-Pro, and MATH-500 drop 1.7 to 2.4 points; CTI-19 declines on CVE->ATT&CK, KQL->Technique, and SigmaHQ rule->Tactics. AthenaBench RMS (+56.0) reflects ATT&CK 17.1 mitigation table recall taught in SFT-2. Public per-benchmark results guided SFT-2 weak-skill additions, and minor post-cutoff/entity overlaps remain (overlap-removed CTI-15 is 70.4). 61 Sigma rule writing test items use model-drafted gold rules. Trained with single seed 42. Must be served with thinking enabled (`chat_template_thinking_on.jinja`); under thinking-off JSON-only prompts, general reasoning drops sharply (most of the gap disappears under standard CoT/boxed prompts).

## Acknowledgment

- Rules read and accepted by: @naufalso, 2026-12-14
