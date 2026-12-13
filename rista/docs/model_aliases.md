# Model aliases for reports

Reports to the user name models by these aliases. The run ID stays in tables as a version tag when it helps.

## Public names (user decision, Dec 12)

RISTA is the name of our released model. The initial PoC submission (MT-v1 + SFT-v2, Dec 7) was the first iteration, a proof of concept before the scale-up, and is called RISTA-PoC. Entries in docs/decisions.md and docs/worklog.md before Dec 12 19:00 use "RISTA" for MT-v1 + SFT-v2; read those as RISTA-PoC. The writeup names the final model RISTA and shows the development path (RISTA-PoC, the scale-up stages, the ablations) with the recipe aliases below.

| Public name | Recipe |
|---|---|
| RISTA | Final release: MT-v2 + SFT-v5 (S2 2 ep), plus the RL v5 GRPO checkpoint if the dev pick keeps one (decided Dec 12 night; v5 is the fallback) |
| RISTA-PoC | MT-v1 + SFT-v2 (R9), the initial PoC model |

Recipe words: MT = mid-training (continued training on CTI corpus plus general replay), K = knowledge continuation (ATT&CK 17.1, CWE and CAPEC fact rows, low learning rate), SFT = supervised fine-tuning (Stage 1 answers with thinking off, then Stage 2 reasoning traces), RL = reinforcement learning on verifiable rewards.

| Alias | Recipe | Run ID |
|---|---|---|
| Gemma base | google/gemma-4-26B-A4B-it, no training | gemma_base |
| MT-v1 | Mid-training v1 only | R3 (r3_midtrain_full, checkpoint-881) |
| MT-v1 + SFT-v2 | MT-v1, then SFT v2 (labels, 25% general), 2 epochs | R9 (r9_midsft_v2tok25label_ep2_full) |
| MT-v1 + SFT-v2 + RL | R9, then DAPO RL, 40 or 60 steps | rl_ck40, rl_ck60 (r9_dapo60) |
| MT-v2 | Mid-training v2 (v2d_g30 mix), 1 epoch | scaleup_midtrain_v2d_g30_full_wb, checkpoint-5077 |
| MT-v2 (2 ep) | Mid-training v2, 2 epochs | scaleup_midtrain_v2d_g30_full_2ep |
| MT-v2 + K | MT-v2 (1 ep), then the knowledge continuation (107 steps) | scaleup_midtrain_v2d_g30_kanneal |
| MT-v2 (2 ep) + K | MT-v2 (2 ep), then the same knowledge continuation | scaleup_midtrain_v2d_g30_2ep_kanneal |
| MT-v2 (2 ep) + K + SFT-v3 | Line D, only if the decision rule passes | scaleup_sft_stage2_v3_2ep_kanneal_full |
| MT-v2 + SFT-v3 | MT-v2, SFT Stage 1 v3, SFT Stage 2 v3c (line A) | scaleup_sft_stage2_v3_full (su_v3a) |
| MT-v2 + K + SFT-v3 | MT-v2 + K, then the same SFT (line B) | scaleup_sft_stage2_v3_kanneal_full (su_v3b) |
| MT-v2 + SFT-v3 (split S1) | Line A with long Stage 1 rows split instead of dropped (line C) | scaleup_sft_stage2_v3split_full (su_v3split) |
| MT-v2 + SFT-v3 (Baseten traces) | Line A with the Nebius traces in Stage 2 replaced by Baseten DeepSeek traces | scaleup_sft_stage2_v4_full (su_v4) |
| MT-v2 + SFT-v3 (S2 2 ep) | Line A with SFT Stage 2 trained 2 epochs | scaleup_sft_stage2_v3_ep2_full (su_v3a_ep2) |
| MT-v2 + SFT-v3 (S2 2 ep) + RL | The 2-epoch Stage 2 model, then GRPO RL, 100 steps | scaleup_rl_v3_grpo_ep2_r (su_v3a_ep2_rl) |
| MT-v2 + SFT-v5 (S2 2 ep) | Line A Stage 1, then SFT Stage 2 on the v5 weak-skill rebuild (v4 Stage 2 + t14 template rows + knowledge MCQ, MISP MCQ, ATE and RMS scenarios, tool calls, math rows + new AnnoCTR rows), 2 epochs | scaleup_sft_stage2_v5_ep2_full (su_v5_ep2) |
| MT-v2 + SFT-v5 (S2 2 ep, no short mitigation rows) | Same without the 5,711 short-reasoning mitigation rows (990 RMS rewrites, 1,721 ATT&CK table, 3,000 extra Procedure→Mitigations), ablation | scaleup_sft_stage2_v5nsm_ep2_full (su_v5nsm_ep2) |
| MT-v2 + SFT-v5 (S2 2 ep) + RL (N steps) | MT-v2 + SFT-v5 (S2 2 ep), then plain GRPO (scaleup_rl_v5_grpo.yaml, 2 epochs = 200 steps x 32 prompts over 3,200 items from a fresh hardness prescreen on that checkpoint); N is the checkpoint step (50, 100, 150, 200) | scaleup_rl_v5_grpo (su_v5_rl_ckN) |
| MT-v2 + SFT-v5 (S2 2 ep) + SDPG (N steps) | Same base, items and schedule, with SDPG (beta 0.2, positive-advantage OPD toward the hinted policy; scaleup_rl_v5_sdpg.yaml) | scaleup_rl_v5_sdpg (su_v5_sdpg_ckN) |
| MT-v2 + SFT-v5.1 (S2 2 ep) | v5 with the 5,295 teacher rewrites of the short mitigation rows (RMS scenarios, extra Procedure→Mitigations, ATT&CK mitigation table) swapped in, 92,500 rows | scaleup_sft_stage2_v51_ep2_full (su_v51_ep2) |
| MT-v2 + SFT-v5.1 + NER (S2 2 ep) | v5.1 plus the 864 teacher-reasoning NER rows | scaleup_sft_stage2_v51nt_ep2_full (su_v51nt_ep2) |
| SFT-v3 S1 + SFT-v5 (no MT) | Ablation A: Gemma base, then SFT Stage 1 v3 and SFT Stage 2 v5 (2 epochs) with the production settings; v5 without mid-training | scaleup_abl_base_s1v3_s2v5_ep2_full (su_abl_a) |
| SFT-v5 S2 only (no MT, no S1) | Ablation B: Gemma base, then SFT Stage 2 v5 (2 epochs) only | scaleup_abl_base_s2v5_ep2_full (su_abl_b) |

Data versions: SFT-v3 Stage 2 trains on v3c, which is v3 without the 883 rows that named a held-out or test CVE (docs/decisions.md, Dec 10).
