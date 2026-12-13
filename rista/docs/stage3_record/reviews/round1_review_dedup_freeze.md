## PR #4 dedup/freeze review: one high finding, which affects the frozen data

### 1. HIGH: the bridge filter lets identical benchmark CVE descriptions into the frozen t04–t06 train/dev sets
**Where:** `src/cybercti/data/dedup.py:290-297` (`extract_filtered_ngrams_and_shingles`).

**What the code does:** it drops any 13-gram in which 6 or more tokens fall inside a "template" 5-gram. A 5-gram counts as template when it occurs in more than 1% of the file's items. CVE prose is mostly stock phrases: "plugin for wordpress is vulnerable to stored cross site scripting via", "allows attacker to execute arbitrary code via the", the VulDB sentences. So almost every 13-gram of a CVE description is dropped.

MinHash does not catch these either. The CVE ID line, the question and the scaffold differ between our prompts and the benchmark prompts, so the filtered-shingle Jaccard comes out at 0.35–0.60 even when the descriptions are identical. This rule is not in `docs/decisions.md` (it only says "after template removal"), so it is an undocumented weakening of "any shared 13-gram".

**Verified on 6 pairs** (srun diagnostic using the real per-file template stats):

| Pair | Shared 13-grams before filtering | After the bridge filter (benchmark side) |
|---|---|---|
| `t04_train_CVE-2023-4960` vs `ctibench_rcm_0660` | 57 | 0 |
| `t04_train_CVE-2022-40361` vs `ctibench_rcm_0551` | 14 (none are template 13-grams) | 0 |
| `t05_dev_CVE-2024-12444` vs `athenabench_vsp_1133` | 61 | 0 |

The last pair is the same CVE: the benchmark item's `source_id` is CVE-2024-12444.

**Size in the frozen `*.clean.jsonl`** (normalized description compared with the description in CTIBench/AthenaBench RCM and VSP):

| Check | t04 | t05 | t06 |
|---|---|---|---|
| Description identical to a benchmark description (train + dev) | 172 + 9 | 205 + 10 | 8 |
| Benchmark items whose description appears inside a clean train/dev description | 238 | 296 | 9 |
| Description identical to one of our own t04–t06 test descriptions, under a different CVE ID (train + dev) | 64 + 2 | 66 + 2 | 0 |

That is 404 exact-description items against benchmarks and 134 against our own test splits. These are lower bounds: they count exact text only, not NVD-edited variants.

**Don't just delete the bridge.** Rerunning dedup with the bridge off, on every train/dev file except t04_train and t05_train, flagged 18,880 more items. In a sample of 25, about half were prompt-scaffold bridges ("…escaping which cwe weaknesses does this vulnerability have…"). Most of the rest were VulDB or other vendor boilerplate. A few were real same-product overlaps.

**Smallest fix:**
- Narrow the bridge to scaffold only, for example template shingles with DF of 50% or more, or shingles taken from the task's fixed prompt text.
- Add an exact and containment check on the normalized core text (for t04–t06, the description with the "CVE ID:" line and the question removed).
- Rerun phase B.

**Test gap:** `test_short_template_boilerplate_bridge_filtered` checks recall only with synthetic unique words, so it cannot catch this.

### 2. MEDIUM: a `TASKS` override in the freeze job quietly shrinks the set of test files dedup compares against
**Where:** `scripts/slurm/stage3_freeze.sbatch` (the `TASKS=${TASKS:-…}` line and `dedup()`'s `"$tasks"/*_test.jsonl`).

**Failure:** phase B and phase A build only the tasks in `TASKS`, and dedup compares only against those tasks' test files. Say someone runs `PHASE=B TASKS=t12,t13,t14` for a partial rebuild, as the stage doc's "rerun phase B if shared code changed" invites. Then the t15, t18 and other test splits are missing from the comparison. Most t12–t14 removals come from matches with t18 test sentences.

**Fix:** refuse a `TASKS` override in the freeze job, or always compare against the test files of every task.

### 3. MEDIUM: the sbatch scripts hard-code paths and never check benchmark versions
**Where:** `scripts/slurm/stage3_freeze.sbatch`, `scripts/slurm/stage3_build.sbatch` and `scripts/slurm/stage3_dedup.sbatch` (default).

**Failure:**
- `ROOT=$PROJECT_DIR/workspace/CyberCTI-stage3` is hard-coded. After the merge, a freeze submitted from the main checkout (for example a new cutoff for a backup model) runs this worktree's code and data. Or it fails once the worktree is removed.
- `data/processed/benchmarks/*.jsonl` is used without checking it against the hashes in `datasets.yaml`. The worklog (12:45) found 14 local copies differ from the manifest.

**Fix:** use `ROOT=${SLURM_SUBMIT_DIR}`, and check the sha256 of each benchmark file against `datasets.yaml` before running dedup.

### 4. LOW: the blocklist includes sentences that only matched other train items
**Where:** `scripts/make_attack_blocklist.py:42-46`.

**What happens:** the script turns every t12–t14 removal into a blocklist entry, including `train_exact` rows (one train item matching another).

**Confirmed:** in `pass1/dedup/removed_ids.jsonl`, `relationship--e039e3d4…` was removed from t12, t13 and t14 as `train_exact` against `18d4782f…`. It is in the committed blocklist, so t15 and t18 drop a sentence that matched no benchmark or test item. Its twin stays in t12–t14 train.

**Fix:** skip rows whose reason starts with `train_exact`.

### 5. LOW: phase B never checks that the committed blocklist still matches phase B's own t12–t14 removals
**What can happen:** if code or benchmarks change after phase A, the blocklist goes stale. This causes no contamination, because phase B dedup still removes whole t15/t18 items, but sentences get over- or under-blocked.

**Fix:** in phase B, regenerate the blocklist to a temporary file and diff it against the committed one.

### 6. LOW: the answer-overlap step leaves the report totals wrong
**Where:** `scripts/stage3_answer_overlap.py`.

**What happens:** the step appends rows to `removed_ids.jsonl` but does not update `contamination_report.json`. That file says `kept` is 342,528; the clean files hold 342,526. A rerun also overwrites `answer_overlap.json` with an empty `removed` list.

**Fix:** update the report totals in the same step, and keep earlier `removed` rows on rerun.

### Checked and fine
- **Clean files:** for all 34 train/dev files, original count minus clean count equals the removed count, and no test rows are in the clean files.
- **Prompts:** every benchmark puts its content in the user message, so ignoring system prompts loses nothing.
- **Determinism:** `imap` keeps chunk order, MinHash parameters are seeded, and tie-breaks are by ID.
- **Template pass:** the large-file streaming pass is an exact pigeonhole count.
- **`set -euo pipefail`** is present, and both freeze phases refuse to run if their output folders already exist.
- **Blocklist effect:** with the blocklist off (pass1), the blocked sentences appear in t15 and t18 train/dev (108 and 98 of the test's 266 search strings). In the frozen files there are 0. The blocklist test does catch leaks.

The scripts for these checks (`diag.py`, `leakprobe.py`, `nobridge.py`) are in `/tmp/claude-70979/s/790586848608/scratchpad/`, with their output in `leak.log` and `nobridge.log`. I did not run t04_train and t05_train with the bridge off, so the 18,880 figure leaves out the two largest files.
