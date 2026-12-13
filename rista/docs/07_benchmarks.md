# 07 Benchmarks

All test only.

## Actor benchmark set first

The t18 cited profile test set, CTIBench and AthenaBench attribution (TAA) and technique extraction (ATE), and base-model profiles of a few publicly named state groups.

## Full CTI set

CTIBench and AthenaBench (all tasks), CyberMetric-500 (the fully human-verified set), the CTI part of RedSage-Bench, AnnoCTR, APTNER, CyNER, LANCE, AZERG, the threat-intel part of CyberSOCEval, CTIConnect, CTI-REALM (microsoft/ACESEvals), the SIGMERGE test set if its license allows, SigmaHQ rules newer than the base model, and Minerva's 12 evaluation sets for comparison.

## General and safety

IFEval, MMLU-Pro, GSM8K or MATH-500, BFCL, a small refusal set.

## Our own

Time-split versions of all 19 tasks, cited profile checks, Sigma rules on Linux, Kubernetes and cloud logs scored by running them.

## Reporting rules

- One prompt format and the same sampling settings for every model.
- Strip reasoning before parsing.
- Report correct/total, parse failures, our score and Minerva's score.
- 3 seeds.
- Log every scorer bug or broken item fixed.
