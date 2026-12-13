# 08 Stage plan

| # | Stage | Days | Output |
| --- | --- | --- | --- |
| 1 | CTI benchmarks set up and fixed, actor set first | Thu Dec 3 to Sat Dec 5 | One command scores any model on every benchmark; reruns match within noise |
| 2 | Base model evaluation | Thu Dec 3 to Fri Dec 4 | Pass 1: every candidate in docs/00 on the same fixed benchmark subset (vLLM, same prompts and sampling). Pass 2: the top 2 or 3 that Halo can train with online RL get 8 samples on 50 prompts per task, mixed groups, pass@8, hedge checks and a small Halo run. Model chosen Friday |
| 3 | Data collection and task generators | Thu Dec 3 to Sat Dec 5 | Sources with licenses; deterministic generators for all 19 tasks; time split; dedup; data frozen Saturday |
| 4 | Data augmentation | Fri Dec 4 to Sun Dec 6 | Mid-training corpus (Fri to Sat); SFT traces (Sun) |
| 5 | Model training | Sat Dec 5 to Tue Dec 8 | PoC on the HPC (mid-train Sat, SFT Sun, RLVR Sun to Mon); final run in Halo on Modal or HF Jobs (Tue) |
| 6 | Evaluation and Sigma extension, in parallel | Fri Dec 4 to Wed Dec 9 | Every checkpoint benchmarked; Sigma runner; t19 joins RL if it works by Sunday |
| 7 | Reporting | Sat Dec 5 to Thu Dec 10 | Initial PoC summary; Halo writeup, cards and submission (Thu 20:00) |

Each stage has a status file in [stages/](stages/) with Plan, Status and Log.
