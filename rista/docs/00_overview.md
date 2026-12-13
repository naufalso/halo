# 00 Overview

RISys-Lab is post-training an open model into a cyber threat intelligence (CTI) generalist called RISTA. It maps vulnerabilities, detections and attack descriptions to MITRE ATT&CK, CWE, CAPEC and CVSS; attributes activity to publicly named threat groups; writes actor profiles where every technique cites a source sentence; and writes Sigma detection rules that are checked by running them on logs. The release name adds the base model size once chosen (for example RISTA-20B). Repo and package: CyberCTI / `cybercti`.

Pitch: accelerating defensive cybersecurity research with CTI generalist reasoning. An analyst gets a mapped, cited first draft to check, from a model that runs on their own hardware.

## Base model

Base model (decided Fri Dec 4). Every candidate is first evaluated on the same fixed benchmarks; then the strongest candidates that Halo can train with online RL get the RL-readiness checks (mixed groups, pass@8, a small Halo run). Candidate pool, by Halo support for online GRPO in the supported matrix (checked Dec 3; re-check on the `competition` branch):

| Group | Model | Track | Size | Released | Online RL in Halo |
| --- | --- | --- | --- | --- | --- |
| A | gpt-oss-20b | ft-gpt-oss | 21B MoE, 3.6B active | Aug 2025 | Yes |
| A | Gemma 4 26B-A4B | ft-gemma | 26B MoE, 4B active | Mar 2026 | Yes (no routing replay) |
| Ref | Qwen3.6-35B-A3B | ft-hf (reference only; see below) | 35B MoE, 3B active | 2026 | Yes |
| B | Gemma 4 12B | ft-gemma | 12B dense | Jun 2026 | Not in the matrix; check |
| B | Ministral-3-8B | ft-mistral | 8B dense | Dec 2025 | Not in the current matrix; check |
| B | Muse Glimmer | ft-meta | 30B dense | Aug 2026 | Not in the matrix; check |
| C | Nemotron 3.5 Lightning 30B-A3B | ft-nemotron | 30B hybrid MoE, 3B active | Aug 2026 | No (SFT only; offline GRPO possibly) |

Group A can follow the full recipe. Group B joins only if Halo support is confirmed. Group C is a comparison point unless the plan drops online RL. Preference (Dec 3): a model-maker partner track, for the partner prizes and a likely less crowded field than ft-hf. Qwen3.6-35B-A3B is evaluated in pass 1 as a strong recent reference; the final choice is made after pass 1. Exact Hugging Face checkpoint IDs and licenses are confirmed during stage 2 and recorded in `configs/models.yaml`. RedSage is reference only, not a base model. The trained model inherits the base model's license.

## Docs index

| Doc | Contents |
| --- | --- |
| [01_competitions.md](01_competitions.md) | White Circle Halo competition rules and deliverables |
| [02_tasks.md](02_tasks.md) | The 19 tasks, reply formats and item format |
| [03_rewards.md](03_rewards.md) | Scorers, draft weights and scorer checks |
| [04_training_recipe.md](04_training_recipe.md) | Mid-training, SFT, RLVR, final run and gates |
| [05_compute_and_environment.md](05_compute_and_environment.md) | HPC facts, Halo constraints, PoC engines and adapters |
| [06_data_sources_and_licensing.md](06_data_sources_and_licensing.md) | Licensing rules and sources to collect |
| [07_benchmarks.md](07_benchmarks.md) | Benchmarks and reporting rules |
| [08_stage_plan.md](08_stage_plan.md) | Stages 1 to 7 with dates and outputs |
| [decisions.md](decisions.md) | Decisions made and open decisions D1 to D9 |
| [worklog.md](worklog.md) | Dated log of each approved step |
| [stages/](stages/) | One status file per stage |

## Calendar

| Day | Milestone |
| --- | --- |
| Thu Dec 3 | Workspace set up; scorer drafts; base sampling trial |
| Fri Dec 4 | Base model chosen |
| Sat Dec 5 | Data frozen; mid-training |
| Sun Dec 6 | SFT and first RLVR; decide whether Sigma writing joins RL |
| Mon Dec 7 | Initial PoC checkpoint complete; RLVR continues |
| Tue Dec 8 | Recipe frozen; final run in Halo from a clean copy |
| Wed Dec 9 | 3-seed evals; clean-checkout rerun test |
| Thu Dec 10 | Halo submission by 20:00 (hard cutoff Fri Dec 11, 02:59) |

All times are Abu Dhabi (UTC+4). The UAE has a long holiday until Sun Dec 6, so the team works part-time until Monday, with the project lead working through the weekend.
