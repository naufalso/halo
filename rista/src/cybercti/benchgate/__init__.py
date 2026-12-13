"""Decontamination gate for the benchmark test coverage scale-up (Phase 2 task G).

Modules:

- ``subject``: subject keys (CVE, GHSA, advisory, ATT&CK G/C/S, CAPEC, rule IDs, names) of every
  indexed training set and the join of candidate or item keys against them. Ported from the Phase 1
  subject inventory (``outputs/benchmark_scaleup/audit/subject_inventory``) with the index folder
  as a parameter.
- ``sentences``: the Track B Phase 1 sentence keys (normalised sentences of 8 or more words, sha1),
  indexed per training set, for the content-level rule.
- ``text``: Stage 3 text decontamination (exact, 13-gram, MinHash) of item prompt and answer text
  against on-disk indexes of the training sets, the public benchmarks and the frozen splits.
- ``blocklist``: training rows with post-cutoff ATT&CK technique or tactic IDs, and the benchmark v2
  item blocklist.

Run only through Slurm (no Python on the login node).
"""
