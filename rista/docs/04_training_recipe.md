# 04 Training recipe

## 1. Mid-training (Sat Dec 5)

About 100 to 200M tokens aimed at the catalogs (ATT&CK, CWE, CAPEC, NVD, detection docs). The base model rewrites source text into four forms (lessons, paraphrases, Q&A, CVE and ATT&CK analysis), following MiST (arXiv 2609.18496), which reported +4.8 points from mid-training in its ablation. A stronger, independent judge checks each rewrite against its source; only accurate rewrites stay. Add general replay text written by the base model. Remove 13-gram overlap with every benchmark and test item. Train on all tokens. Skip this stage if it is not ready by Sunday noon.

Reason: RLVR cannot add knowledge the base model never samples (Yue et al., arXiv 2504.13837), and raw-text continued pretraining hurts prompting (AdaptLLM, ICLR 2024).

## 2. SFT (Sun Dec 6)

The model's own verified traces. Sample 8 answers per training item; keep traces whose answer passes our scorer. For items never solved, rewrite with the gold answer as a hint (STaR-style); drop any trace that mentions the hint; cap their share. Use a stronger teacher only for items still unsolved, capped, after checking its API terms allow release. A judge checks only that the reasoning supports the answer. Mix in 20 to 30% general data.

Reason: training on the model's own outputs forgets less (SDFT, ACL 2024; Retaining by Doing, ICML 2026).

## 3. RLVR (Sun Dec 6 to Mon Dec 7)

GRPO with our rewards. In Halo this is `grpo/environmental` with a single-turn custom environment (`max_turns: 1`) whose grade calls our scorers. SDPG (`grpo/online --use_sdpg=true`) only for tasks with few mixed groups. Small KL penalty, starting at 0.02. Answer hints can hurt thinking models such as gpt-oss (a 2026 review, arXiv 2608.25936, reports up to 17% relative drops), so test hinted methods on a small trial first.

## 4. Final run (Tue Dec 8)

Rerun the frozen recipe in Halo from a clean copy with a fixed seed. Judges retrain from this.

## Gates

A stage stays only if it beats the previous checkpoint on held-out items without losing general skills. Sunday checkpoint: held-out scores rising, no cheats in 50 answers read by a person, general skills within about 2 points of the base model.
