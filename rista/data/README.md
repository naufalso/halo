# Data

Data lives outside git. `data/raw/`, `data/interim/` and `data/processed/` are gitignored.

The private Hugging Face dataset repo `RISys-Lab/CyberCTI-Benchmarks` is the store of record (docs/decisions.md, Step 18). Fetch everything into a fresh checkout with:

```bash
python -m cybercti.hub pull --raw
```

This downloads each benchmark at the revision pinned in `datasets.yaml`, checks the Parquet and JSONL sha256, and writes `data/processed/benchmarks/*.jsonl`. With `--raw` it also fetches `data/raw` and checks each file against `hub.yaml`. Run it from the repository root as a Slurm job, not on the login node.

`pull` checks every local file and every download before it writes anything. The benchmarks and `data/raw` are handled one after the other, so a failure leaves each part either fully updated or untouched. Files that already match are not downloaded. A local file with different content is refused unless `--force` is passed. A dataset that is not on the Hub yet (rebuilt with `--update-manifest` but not pushed) is skipped with a warning, or refused if it is named in `--names`.

The manifests in `data/manifests/` record what each file is and where it lives:

- `sources.yaml`: one entry per source with name, url, version, revision, fetched, license and train_ok. `version` is the upstream branch or release the file came from; `revision`, set for Hugging Face sources, is the exact commit the builders load.
- `datasets.yaml`: one entry per frozen dataset with name, hf_repo, hf_revision, hf_path, git_commit, git_dirty, seed, rows, created, sha256 (of the JSONL file), parquet_sha256, local_path, train_ok and notes.
- `hub.yaml`: the repo and revision of the `raw/` upload and the sha256 of every file under `data/raw`.

Builders refuse to replace a frozen dataset whose sha256 changed unless `--update-manifest` is passed. A rebuild with identical bytes keeps the entry's Hub fields and the git_commit, git_dirty, seed and created of the build that first made those bytes. After a deliberate new version, run `scripts/push_datasets_to_hub.py` to upload it and record the new revision. The upload needs a full `data/raw` (run `pull --raw` first in a fresh checkout); it refuses to drop a raw file that `hub.yaml` tracks unless `--allow-raw-removal` is passed.

## Stage 3 training data

Training and dev data live in a separate private repo, `RISys-Lab/CyberCTI-Train`, so a test item cannot reach training by path (docs/decisions.md, Step 18). Each Stage 3 task's test split goes to `RISys-Lab/CyberCTI-Benchmarks` as `benchmarks/<task>_test_c<cutoff>/test.parquet`. Both are registered in `datasets.yaml`, so the same `pull` command fetches them:

```bash
python -m cybercti.hub pull --names t12_train_c2025-07-01,t12_test_c2025-07-01
python -m cybercti.hub pull --no-benchmarks --stage3-raw --stage3-only raw/sources/nvd/
```

Without `--names`, `pull` fetches every dataset, the Stage 3 ones included. The train and dev files are the dedup clean files and land at `data/processed/stage3/<cutoff>/tasks/<task>_{train,dev}.clean.jsonl`; test files at `<task>_test.jsonl`. `--stage3-raw` fetches the Stage 3 sources into `data/raw/sources/` (without `.git` directories; CISA advisories by US agencies alone), the licence texts into `data/raw/licenses/` and the git date caches into `data/interim/`, checking each file against `data/manifests/hub_stage3.yaml`. The training repo's `NOTICE.md` lists each source's licence and holds the MITRE licence texts.
The Hub copy of `cisa_advisories/advisories.jsonl` holds only the US-government rows, so in a checkout that has the full file `--stage3-raw` stops on it; use `--stage3-only` with another prefix, or `--force` to replace the full file with the filtered one.

The data is rebuilt with `scripts/slurm/stage3_freeze.sbatch` (two phases per cutoff, see docs/stages/03_data_and_generators.md) and uploaded with `scripts/push_stage3_to_hub.py`, which only adds or, with `--update`, replaces files of its own cutoff. `scripts/push_datasets_to_hub.py` handles only entries registered to the benchmark repo and skips `data/raw/sources/`.

Licensing rules and the list of sources are in `docs/06_data_sources_and_licensing.md`.
