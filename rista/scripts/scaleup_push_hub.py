"""Push scale-up v2 datasets to the private Hub repos as Parquet, one schema per config.

Dry run by default. For every config named with --config it:
  1. checks the source JSONL against its SHA256SUMS or report, and refuses any path that holds
     raw_local_never_publish or lies under outputs/scaleup/web/;
  2. converts the JSONL to zstd Parquet shards (about --target-mb each) with one explicit schema:
     optional columns absent from a row are null, `messages` and `prompt` are lists of
     {role, content, reasoning} structs, keys outside the schema stop the run;
  3. reads the Parquet back and compares row count, id order and every row (nulls and absent keys
     count as equal) with the JSONL, and writes conversion.json next to the shards;
  4. writes the folder card, NOTICE and reports, and the new root README: the README on the Hub at
     its current revision with the new entries added to its YAML `configs:` and a section appended
     at the end (old front matter keys and old body kept byte for byte);
  5. loads every new config from the staging folder with datasets.load_dataset (streaming) and
     counts its rows.
Staged files go under --staging/<repo name>/, laid out as on the Hub; existing staged data is
reused after a sha256 check and never overwritten.

With --push (user approval needed): checks the token's org, that the repo is one of the two
allowed repos and private, that no new path exists on the Hub yet, uploads in one commit with
parent_commit set to the revision the README was read at, streams every pushed file back to
compare sha256, checks that every earlier file kept its blob, loads each new config from the
Hub, and appends one entry per Parquet shard to data/manifests/datasets.yaml.

SFT configs come per build version (sft_specs): v3a is the set already on the Hub and renders
the same cards; v3 (the version used for training) adds a Stage 2 AnnoCTR config (CC-BY-SA-4.0,
checked against its assembly report) and the overlap gate on every config.

Later configs (later_specs): sft_stage2_v3c and its AnnoCTR config (v3 minus the rows that name a held-out
CVE), sft_stage2_v4 and rlvr_v3 (optional: skipped with a message while their source file is missing, and the
run exits before any Hub call when nothing is left), and the four folders of the Modal rerun
(midtrain_v2_g30_postcut, midtrain_knowledge_v1_mix_postcut, sft_stage1_v3_main_split,
sft_stage1_v3_annoctr_cc_by_sa_off). Each is a new config in a new folder; the README and every other path
are checked against the live Hub tree, so an existing config name or path stops the run. One repo and one
commit per run; stage each run in its own --staging folder (the staged root README is tied to the Hub
revision it was read at, so after one push to a repo the next run needs a fresh --staging).

v5 configs (v5_specs, Dec 11): sft_stage2_v5, sft_stage2_v5_cc_by_sa (CC-BY-SA-4.0) and sft_stage2_v5nsm
(the ablation file, checked to be sft_stage2_v5 minus the short-reasoning mitigation rows).

RL v5 config (rl_v5_specs, Dec 12): rlvr_v5, the train items the RL v5 GRPO and SDPG runs read, checked against
select_report.json and a SHA256SUMS written into the staging folder (hub_staging/rlvr_v5/source/).

Usage: python scripts/scaleup_push_hub.py --config midtrain_v2_g30 --config midtrain_v2_full \
    --staging $PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/hub_staging [--push]
  SFT v3: --config sft_stage2_v3 --config sft_stage2_v3_annoctr_cc_by_sa --config sft_stage1_v3 \
    --config sft_stage1_v3_annoctr_cc_by_sa --staging .../hub_staging/part3
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file

MIDTRAIN_REPO = "RISys-Lab/CyberCTI-Midtrain"
SFT_REPO = "RISys-Lab/CyberCTI-SFT"
ALLOWED_REPOS = (MIDTRAIN_REPO, SFT_REPO)
OUT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup")
ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "data/manifests/third_party_notices.md"
ROW_GROUP = 5000
GEMMA = "google/gemma-4-26B-A4B-it@4d7ae49"


def forbidden(path: str | Path) -> bool:
    """Paths that must never be uploaded: raw Tier-2 text and anything from the web crawl."""
    s = str(path).replace("\\", "/")
    return "raw_local_never_publish" in s or "outputs/scaleup/web/" in s


# ---------------------------------------------------------------------------- schemas


def _schemas():
    import pyarrow as pa

    msg = pa.struct([("role", pa.string()), ("content", pa.string()), ("reasoning", pa.string())])
    s = pa.string()
    midtrain = pa.schema([
        ("id", s), ("messages", pa.list_(msg)), ("reasoning_effort", s), ("source", s),
        ("source_id", s), ("form", s), ("title", s), ("phrasing", pa.int64()), ("domain", s),
        ("license", s),
    ])
    rlvr = pa.schema([
        ("id", s), ("task", s), ("bucket", s), ("source", s), ("prompt", pa.list_(msg)),
        ("answer", s), ("reward_ref", s), ("base_n_pass", pa.int64()), ("base_n", pa.int64()),
    ])
    sft = pa.schema([
        ("id", s), ("task", s), ("source", s), ("sample_idx", pa.int64()), ("messages", pa.list_(msg)),
        ("reasoning_effort", s), ("source_api", s), ("hinted", pa.bool_()),
    ])
    return {"midtrain": midtrain, "rlvr": rlvr, "sft": sft}


MSG_COLS = ("messages", "prompt")
MSG_KEYS = {"role", "content", "reasoning"}


# ---------------------------------------------------------------------------- specs


@dataclass
class Spec:
    config: str
    repo: str
    group: str  # Hub folder holding the card, NOTICE and the config folders
    folder: str  # Hub folder of the Parquet shards
    kind: str  # schema name
    sources: list[Path]
    check: Callable[[Spec], list[str]]  # source integrity problems
    report: Path | None = None
    extras: list[tuple[Path, str]] = field(default_factory=list)
    stat_cols: tuple[str, ...] = ()
    cross: tuple[tuple[str, str], ...] = ()
    licence: str = "other"
    unique: tuple[str, ...] | None = ("id",)  # columns whose values must be unique; None: no check
    # (version, report) of the version this one replaces; cards compare counts with it
    previous: tuple[str, Path] | None = None
    # Configs added after v3 (derived_card): a source file that is not there yet skips the config when
    # optional is true (every other config fails loudly); rows is the count the build report promises.
    optional: bool = False
    rows: int | None = None
    title: str = ""
    blurb: str = ""  # what the config is, one paragraph for the folder card and the root README
    terms: str = ""  # licence paragraph of the folder card
    facts: Callable[[Spec, dict], str] | None = None  # build facts read from the report at card time
    stat_limit: int = 15  # most values per count table in derived_card
    note: str = ""  # appended to the data manifest notes


def _sums(path: Path) -> dict[str, str]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            sha, name = ln.split()
            out[name.lstrip("*")] = sha
    return out


def check_against(sums_file: Path | None, report: Path | None) -> Callable[[Spec], list[str]]:
    """Each source file must match SHA256SUMS (when given) and the report's outputs list."""

    def run(spec: Spec) -> list[str]:
        problems = []
        want: dict[str, str] = {}
        if sums_file is not None:
            want.update(_sums(sums_file))
        if report is not None:
            rep = json.loads(report.read_text(encoding="utf-8"))
            outs = rep.get("outputs") or []
            if isinstance(outs, dict):
                outs = [{"file": v.get("path", k), "sha256": v["sha256"]} for k, v in outs.items()]
            for o in outs:
                name = Path(o["file"]).name
                if name in want and want[name] != o["sha256"]:
                    problems.append(f"{name}: SHA256SUMS and report disagree")
                want.setdefault(name, o["sha256"])
        for f in spec.sources:
            if f.name not in want:
                problems.append(f"{f.name}: not listed in SHA256SUMS or the report")
            elif sha256_file(f) != want[f.name]:
                problems.append(f"{f.name}: sha256 differs from SHA256SUMS or the report")
        return problems

    return run


def specs(out: Path = OUT) -> dict[str, Spec]:
    g30 = out / "midtrain_v2/final/v2d_g30"
    full = out / "midtrain_v2/final/v2d"
    rl = out / "rlvr_v2_final/b"
    mt_stats = ("source", "form", "domain", "license", "reasoning_effort")
    return {
        "midtrain_v2_g30": Spec(
            "midtrain_v2_g30", MIDTRAIN_REPO, "midtrain/v2", "midtrain/v2/g30", "midtrain",
            sorted(g30.glob("midtrain-*.jsonl")),
            check_against(g30 / "SHA256SUMS", g30 / "report.json"),
            report=g30 / "report.json",
            extras=[(g30 / "report.json", "midtrain/v2/g30/report.json"),
                    (g30 / "SHA256SUMS", "midtrain/v2/g30/source_jsonl_SHA256SUMS")],
            stat_cols=mt_stats, cross=(("source", "form"),),
        ),
        "midtrain_v2_full": Spec(
            "midtrain_v2_full", MIDTRAIN_REPO, "midtrain/v2", "midtrain/v2/full", "midtrain",
            sorted(full.glob("midtrain-*.jsonl")),
            check_against(None, full / "report.json"),
            report=full / "report.json",
            extras=[(full / "report.json", "midtrain/v2/full/report.json")],
            stat_cols=mt_stats, cross=(("source", "form"),),
        ),
        "rlvr_v2": Spec(
            "rlvr_v2", SFT_REPO, "rlvr/v2", "rlvr/v2/data", "rlvr",
            [rl / "rlvr_v2_items.jsonl"],
            check_against(None, rl / "rlvr_v2_report.json"),
            report=rl / "rlvr_v2_report.json",
            extras=[(rl / "rlvr_v2_report.json", "rlvr/v2/rlvr_v2_report.json"),
                    (rl / "README.md", "rlvr/v2/build_notes.md")],
            stat_cols=("task", "bucket", "source"),
        ),
        **sft_specs(out, "v3a"),
        **sft_specs(out, "v3", previous="v3a"),
        **later_specs(out),
        **v5_specs(out),
        **rl_v5_specs(out),
    }


def sft_specs(out: Path, v: str, previous: str | None = None) -> dict[str, Spec]:
    """SFT Stage 2 and Stage 1 configs of one build version.

    v3a (already on the Hub) gives exactly the specs it was pushed with. Later versions add the
    overlap gate to Stage 2, copy the overlap report into both groups, count source_api in the
    Stage 1 AnnoCTR config, and add the Stage 2 AnnoCTR config (Gemma traces on AnnoCTR t20
    items, CC-BY-SA-4.0, checked against its assembly report)."""
    s2 = out / f"sft_stage2/final/cti_traces_{v}-tok25"
    s2a = out / f"sft_stage2/final/cti_traces_{v}"
    s2cc = out / f"sft_stage2_cc/final/cti_traces_{v}"
    s1 = out / f"sft_stage1_{v}"
    ov = out / f"tmp/overlap_{v}.json"
    legacy = v == "v3a"
    gate = zero_overlap(ov) if legacy else both(zero_overlap(ov), overlap_lists(ov))
    tok_check = check_token_cap(s2 / "token_cap_report.json", s2a / "assembly_report.json")
    out_specs = {
        f"sft_stage2_{v}": Spec(
            f"sft_stage2_{v}", SFT_REPO, f"sft_stage2/{v}", f"sft_stage2/{v}/data", "sft",
            [s2 / "sft_train.jsonl"],
            tok_check if legacy else both(tok_check, gate),
            report=s2 / "token_cap_report.json",
            extras=[(s2 / "token_cap_report.json", f"sft_stage2/{v}/token_cap_report.json"),
                    (s2a / "assembly_report.json", f"sft_stage2/{v}/assembly_report.json"),
                    (s2a / "overlap_id_check.json", f"sft_stage2/{v}/overlap_id_check.json")]
            + ([] if legacy else [(ov, f"sft_stage2/{v}/{ov.name}")]),
            stat_cols=("task", "source_api", "reasoning_effort", "hinted"), unique=None,
            cross=() if legacy else (("task", "source"),),
            previous=(previous, out / f"sft_stage2/final/cti_traces_{previous}-tok25/token_cap_report.json")
            if previous else None,
        ),
    }
    if not legacy:
        out_specs[f"sft_stage2_{v}_annoctr_cc_by_sa"] = Spec(
            f"sft_stage2_{v}_annoctr_cc_by_sa", SFT_REPO, f"sft_stage2/{v}",
            f"sft_stage2/{v}/annoctr_cc_by_sa", "sft",
            [s2cc / "sft_train.jsonl"],
            both(check_assembly(s2cc / "assembly_report.json"), gate),
            report=s2cc / "assembly_report.json",
            extras=[(s2cc / "assembly_report.json", f"sft_stage2/{v}/annoctr_cc_by_sa/assembly_report.json")],
            stat_cols=("task", "source", "source_api", "reasoning_effort", "hinted"),
            unique=("id", "sample_idx"), licence="cc-by-sa-4.0",
        )
    s1_prev = (previous, out / f"sft_stage1_{previous}/report.json") if previous else None
    out_specs[f"sft_stage1_{v}"] = Spec(
        f"sft_stage1_{v}", SFT_REPO, f"sft_stage1/{v}", f"sft_stage1/{v}/main", "sft",
        [s1 / "sft_stage1.jsonl"], both(check_against(None, s1 / "report.json"), gate),
        report=s1 / "report.json",
        extras=[(s1 / "report.json", f"sft_stage1/{v}/report.json"),
                (ov, f"sft_stage1/{v}/{ov.name}")],
        stat_cols=("task", "source", "reasoning_effort", "source_api"), previous=s1_prev,
    )
    out_specs[f"sft_stage1_{v}_annoctr_cc_by_sa"] = Spec(
        f"sft_stage1_{v}_annoctr_cc_by_sa", SFT_REPO, f"sft_stage1/{v}",
        f"sft_stage1/{v}/annoctr_cc_by_sa", "sft",
        [s1 / "sft_stage1_annoctr_cc_by_sa.jsonl"],
        both(check_against(None, s1 / "report.json"), gate),
        report=s1 / "report.json",
        stat_cols=("task", "source", "reasoning_effort") + (() if legacy else ("source_api",)),
        licence="cc-by-sa-4.0", previous=s1_prev,
    )
    return out_specs


V5_TERMS = ("Prompts come from the CyberCTI Stage 3 train split, MITRE ATT&CK (Enterprise, Mobile and ICS), CWE and "
            "CAPEC (CVE and MITRE Terms of Use), CISA ICS advisories (US government works) and MISP galaxy clusters "
            "(CC0-1.0 or BSD-2-Clause). Math prompts and gold: nvidia/Nemotron-Cascade-RL-Math (CC-BY-4.0). General "
            "chat and STEM prompts: nvidia/Nemotron-Cascade-2-SFT-Data (NVIDIA Open Model License). Gemma 4 replies: "
            "Apache-2.0. Teacher replies: DeepSeek-V4.1-Flash (MIT weights) through the Mistral and Baseten APIs. "
            "Notices in the folder NOTICE.md. Private; for the CyberCTI project only.")
MODAL_FINAL = "modal_final_v3"
V3C_TERMS = ("Prompts come from the CyberCTI Stage 3 train split (CVE Terms of Use, MITRE ATT&CK, CWE and CAPEC "
             "Terms of Use; notices in the folder NOTICE.md). Gemma 4 replies: Apache-2.0. General prompts: "
             "nvidia/Nemotron-Cascade-2-SFT-Data (NVIDIA Open Model License). Private; for the CyberCTI project only.")


def later_specs(out: Path) -> dict[str, Spec]:
    """Configs added after SFT v3 (Dec 10): Stage 2 v3c and v4, RL v3, and the four folders the Modal rerun
    needs. Each is a new config in a new folder; no existing Hub path is reused. Nothing is read here."""
    s2c = out / "sft_stage2/final/cti_traces_v3c-tok25"
    s2c_cc = out / "sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl"
    s2v3 = out / "sft_stage2/final/cti_traces_v3-tok25/sft_train.jsonl"
    s2v3_cc = out / "sft_v3_train/sft_stage2_annoctr_cc_by_sa.jsonl"
    ov = out / "tmp/overlap_v3.json"
    v4 = out / "sft_stage2/final/cti_traces_v4-tok25"
    rl = out / "rl_v3/train"
    mf = out / MODAL_FINAL
    g30 = mf / "midtrain_v2d_g30_postcut"
    km = mf / "knowledge_mix_postcut"
    sp = mf / "sft_stage1_split_v2"
    off = out / "sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl"
    mt_stats = ("source", "form", "domain", "license", "reasoning_effort")
    s1_stats = ("task", "source", "reasoning_effort", "source_api")
    return {
        "sft_stage2_v3c": Spec(
            "sft_stage2_v3c", SFT_REPO, "sft_stage2/v3c", "sft_stage2/v3c/data", "sft",
            [s2c / "sft_train.jsonl"],
            both(check_v3c(s2c / "report.json", s2c / "SHA256SUMS", "main", s2v3), zero_overlap(ov)),
            report=s2c / "report.json",
            extras=[(s2c / "report.json", "sft_stage2/v3c/report.json"),
                    (s2c / "SHA256SUMS", "sft_stage2/v3c/source_jsonl_SHA256SUMS"),
                    (s2c / "dropped.jsonl", "sft_stage2/v3c/dropped.jsonl")],
            stat_cols=("task", "source_api", "reasoning_effort", "hinted"), unique=None,
            cross=(("task", "source"),), rows=69013,
            blurb=("SFT Stage 2 v3c, the Stage 2 data of the final run: `sft_stage2_v3` minus 880 rows that name a "
                   "held-out CVE in a user turn or a test or benchmark CVE anywhere (drop-only; no row added or edited)."),
        ),
        "sft_stage2_v3c_annoctr_cc_by_sa": Spec(
            "sft_stage2_v3c_annoctr_cc_by_sa", SFT_REPO, "sft_stage2/v3c",
            "sft_stage2/v3c/annoctr_cc_by_sa", "sft", [s2c_cc],
            both(check_v3c(s2c / "report.json", out / "sft_v3_train/SHA256SUMS_stage2_v3c_bn", "cc", s2v3_cc),
                 zero_overlap(ov)),
            report=s2c / "report.json",
            extras=[(out / "sft_v3_train/SHA256SUMS_stage2_v3c_bn",
                     "sft_stage2/v3c/annoctr_cc_by_sa/source_jsonl_SHA256SUMS")],
            stat_cols=("task", "source", "source_api", "reasoning_effort", "hinted"),
            unique=("id", "sample_idx"), licence="cc-by-sa-4.0", rows=1673,
            blurb=("The AnnoCTR traces of SFT Stage 2 v3c: `sft_stage2_v3_annoctr_cc_by_sa` minus 3 rows (drop-only). "
                   "Licensed CC-BY-SA-4.0 (share-alike); keep it apart from the other configs."),
        ),
        "sft_stage2_v4": Spec(
            "sft_stage2_v4", SFT_REPO, "sft_stage2/v4", "sft_stage2/v4/data", "sft",
            [v4 / "sft_train.jsonl"], check_v4(v4 / "swap_report.json", v4 / "SHA256SUMS", s2c / "sft_train.jsonl"),
            report=v4 / "swap_report.json",
            extras=[(v4 / "swap_report.json", "sft_stage2/v4/swap_report.json")],
            stat_cols=("task", "source_api", "reasoning_effort", "hinted"), unique=None,
            cross=(("task", "source"),), optional=True,
            title="CyberCTI SFT Stage 2 v4 (Baseten replacement traces)",
            blurb=("SFT Stage 2 v4 is `sft_stage2_v3c` with the teacher rows that came through the Nebius API "
                   "replaced by new teacher traces through the Baseten API (rows that no candidate could replace "
                   "are dropped). Every other row is byte for byte the v3c row. The AnnoCTR traces are not "
                   "changed: a Stage 2 run on v4 trains this config plus `sft_stage2_v3c_annoctr_cc_by_sa`."),
            terms=V3C_TERMS, facts=v4_facts),
        "rlvr_v3": Spec(
            "rlvr_v3", SFT_REPO, "rlvr/v3", "rlvr/v3/data", "rlvr", [rl / "train_items.jsonl"],
            check_rl_v3(rl / "select_report.json"), report=rl / "select_report.json",
            extras=[(rl / "select_report.json", "rlvr/v3/select_report.json")],
            stat_cols=("task",), optional=True,
            title="CyberCTI RLVR v3 train items",
            blurb=("The prompt items of the Stage 5 online RL run v3 (Halo GRPO), selected from the RL v3 pool by a "
                   "prescreen of the SFT Stage 2 model: rows whose sampled rewards spread, taken in the stratum "
                   "mix of the smoke run (`scripts/scaleup_rl_v3.py select`). Same columns as `rlvr_v2`; "
                   "`bucket`, `source` and `answer` are null here because the trainer view keeps only `id`, "
                   "`task`, `prompt`, `reward_ref`, `base_n_pass` and `base_n`."),
            terms=("CTI prompts come from the CyberCTI Stage 3 train split; each item's `reward_ref` names the "
                   "licence of its source record (notices in the folder NOTICE.md). General prompts: "
                   "nvidia/Nemotron-Cascade-2-RL-data (ODC-By) and nvidia/Nemotron-Cascade-RL-Math (CC-BY-4.0). "
                   "Private; for the CyberCTI project only."),
            facts=rl_v3_facts),
        "midtrain_v2_g30_postcut": Spec(
            "midtrain_v2_g30_postcut", MIDTRAIN_REPO, "midtrain/v2/g30_postcut", "midtrain/v2/g30_postcut",
            "midtrain", sorted(g30.glob("midtrain-*.jsonl")),
            both(check_sums(g30 / "SHA256SUMS"), check_postcut(g30 / "report.json")),
            report=g30 / "report.json",
            extras=[(g30 / "report.json", "midtrain/v2/g30_postcut/report.json"),
                    (g30 / "SHA256SUMS", "midtrain/v2/g30_postcut/source_jsonl_SHA256SUMS"),
                    (g30 / "dropped_rows.jsonl", "midtrain/v2/g30_postcut/dropped_rows.jsonl")],
            stat_cols=mt_stats, rows=585896,
            title="CyberCTI mid-training v2 g30, post-cutoff ATT&CK IDs removed",
            blurb=("`midtrain_v2_g30` without the rows that name an ATT&CK technique or tactic ID created on or "
                   "after 2025-07-01 (the 39 IDs of the Dec 10 benchmark audit). Kept rows are the `midtrain_v2_g30` "
                   "rows byte for byte, in the same order. The Modal rerun trains this config."),
            terms=("Same sources and licences as `midtrain_v2_g30` (see `midtrain/v2/README.md` and "
                   "`midtrain/v2/NOTICE.md`). Private; for the CyberCTI project only."),
            facts=postcut_facts),
        "midtrain_knowledge_v1_mix_postcut": Spec(
            "midtrain_knowledge_v1_mix_postcut", MIDTRAIN_REPO, "midtrain/knowledge_v1/mix_postcut",
            "midtrain/knowledge_v1/mix_postcut", "midtrain", sorted(km.glob("midtrain-*.jsonl")),
            both(check_sums(km / "SHA256SUMS"), check_postcut(km / "report.json")),
            report=km / "report.json",
            extras=[(km / "report.json", "midtrain/knowledge_v1/mix_postcut/report.json"),
                    (km / "SHA256SUMS", "midtrain/knowledge_v1/mix_postcut/source_jsonl_SHA256SUMS"),
                    (km / "dropped_rows.jsonl", "midtrain/knowledge_v1/mix_postcut/dropped_rows.jsonl")],
            stat_cols=mt_stats, rows=29793,
            title="CyberCTI knowledge continuation mix v1, post-cutoff ATT&CK IDs removed",
            blurb=("The mix for the short low-learning-rate continuation after mid-training (branch B of the "
                   "Modal rerun): 22,205 catalog knowledge rows in three forms (list, prose, table) built "
                   "from pre-cutoff ATT&CK, CWE and CAPEC catalogs, plus replay rows sampled from "
                   "`midtrain_v2_g30` at a 3 to 1 ratio, minus the rows that name an ATT&CK ID created on or "
                   "after 2025-07-01 (60 rows; all of them replay rows). Kept rows are the mix rows byte for "
                   "byte."),
            terms=("Knowledge rows are built from MITRE ATT&CK, CWE and CAPEC (MITRE Terms of Use); replay rows "
                   "keep the licences of `midtrain_v2_g30` (see `midtrain/v2/NOTICE.md`). Private; for the "
                   "CyberCTI project only."),
            facts=postcut_facts),
        "sft_stage1_v3_main_split": Spec(
            "sft_stage1_v3_main_split", SFT_REPO, "sft_stage1/v3/main_split", "sft_stage1/v3/main_split", "sft",
            [sp / "sft_stage1.jsonl"],
            both(check_sums(sp / "SHA256SUMS"), check_split(sp / "report.json", out / "sft_stage1_v3/sft_stage1.jsonl")),
            report=sp / "report.json",
            extras=[(sp / "report.json", "sft_stage1/v3/main_split/report.json"),
                    (sp / "SHA256SUMS", "sft_stage1/v3/main_split/source_jsonl_SHA256SUMS"),
                    (sp / "split_rows.jsonl", "sft_stage1/v3/main_split/split_rows.jsonl")],
            stat_cols=s1_stats, rows=299459,
            title="CyberCTI SFT Stage 1 v3, long rows split",
            blurb=("`sft_stage1_v3` with the rows over 16,384 tokens split at turn boundaries instead of being "
                   "dropped by the trainer at load (id suffix `#partKofN`); chat rows keep only their first "
                   "chunk. Rows at or under the limit are the `sft_stage1_v3` rows byte for byte. The Modal "
                   "rerun trains this config with `sft_stage1_v3_annoctr_cc_by_sa_off`."),
            terms=("Same sources and licences as `sft_stage1_v3` (see `sft_stage1/v3/README.md` and "
                   "`sft_stage1/v3/NOTICE.md`). Private; for the CyberCTI project only."),
            facts=split_facts),
        "sft_stage1_v3_annoctr_cc_by_sa_off": Spec(
            "sft_stage1_v3_annoctr_cc_by_sa_off", SFT_REPO, "sft_stage1/v3/annoctr_cc_by_sa_off",
            "sft_stage1/v3/annoctr_cc_by_sa_off", "sft", [off],
            check_sums(out / "sft_v3_train/SHA256SUMS_stage1"),
            extras=[(out / "sft_v3_train/SHA256SUMS_stage1", "sft_stage1/v3/annoctr_cc_by_sa_off/source_jsonl_SHA256SUMS")],
            stat_cols=("task", "source", "reasoning_effort", "source_api"), licence="cc-by-sa-4.0", rows=3025,
            title="CyberCTI SFT Stage 1 v3 AnnoCTR rows, thinking-off copy",
            blurb=("The same AnnoCTR rows as `sft_stage1_v3_annoctr_cc_by_sa` (3,025 rows) with `reasoning_effort` "
                   "set, which the Stage 1 config needs. The other copy has no `reasoning_effort` and cannot be "
                   "trained by that config. Licensed CC-BY-SA-4.0 (share-alike); keep it apart from the other "
                   "configs."),
            terms=("Derived from AnnoCTR (Lange et al., Bosch Center for AI), CC-BY-SA-4.0; see the folder "
                   "LICENSE.md. Private; for the CyberCTI project only.")),
    }


# The short-reasoning mitigation rows that the v5 ablation file leaves out, by `source`.
V5NSM_DROPPED = {"teacher_v5_fast_rewrite": 990, "template_attack_table_17_1": 1721, "template_gold_t14_extra": 3000}
V5_ASSEMBLE = ("outputs/coordinator/v5_assemble/assemble.py (not in git, sha256 4eb12f46e700); plain concatenation, "
               "no seed")


def v5_specs(out: Path) -> dict[str, Spec]:
    """SFT Stage 2 v5, its CC-BY-SA t20 file and the ablation file without the short-reasoning mitigation rows
    (Dec 11). Nothing is read here."""
    d = out / "sft_stage2/final/cti_traces_v5"
    asm, sums, sums_nsm = d / "assembly_report.json", d / "SHA256SUMS", d / "SHA256SUMS_noshortmit"
    main = d / "sft_train.jsonl"
    teacher, template = out / "v5_rows/teacher/report.json", out / "v5_rows/template/report.json"
    stats = ("task", "source")
    return {
        "sft_stage2_v5": Spec(
            "sft_stage2_v5", SFT_REPO, "sft_stage2/v5", "sft_stage2/v5/data", "sft", [main],
            check_v5(sums, asm, "main"), report=asm,
            extras=[(asm, "sft_stage2/v5/assembly_report.json"),
                    (sums, "sft_stage2/v5/source_jsonl_SHA256SUMS"),
                    (teacher, "sft_stage2/v5/teacher_rows_report.json"),
                    (template, "sft_stage2/v5/template_rows_report.json")],
            stat_cols=stats, stat_limit=100, unique=None, rows=85679,
            title="CyberCTI SFT Stage 2 v5",
            blurb=("SFT Stage 2 v5, thinking-on rows for the CyberCTI model (Gemma 4 26B-A4B base): the "
                   "`sft_stage2_v4` rows plus new rows for weak skills (mitigation tables, knowledge and MISP "
                   "multiple choice, technique and mitigation scenarios, tool calls, math). The v5 training run "
                   "(`scaleup_sft_stage2_v5_ep2_full`) trains this config together with `sft_stage2_v5_cc_by_sa`."),
            terms=V5_TERMS, facts=v5_facts, note=f"Source JSONL assembled by {V5_ASSEMBLE}."),
        "sft_stage2_v5_cc_by_sa": Spec(
            "sft_stage2_v5_cc_by_sa", SFT_REPO, "sft_stage2/v5", "sft_stage2/v5/cc_by_sa", "sft",
            [d / "sft_stage2_cc_by_sa_v5.jsonl"], check_v5(sums, asm, "cc"), report=asm,
            stat_cols=stats, unique=("id", "sample_idx"), licence="cc-by-sa-4.0", rows=6821,
            blurb=("The t20 NER rows of SFT Stage 2 v5 whose text comes from AnnoCTR. Licensed CC-BY-SA-4.0 "
                   "(share-alike); keep it apart from the other configs."),
            facts=v5_cc_facts, note=f"Source JSONL assembled by {V5_ASSEMBLE}."),
        "sft_stage2_v5nsm": Spec(
            "sft_stage2_v5nsm", SFT_REPO, "sft_stage2/v5nsm", "sft_stage2/v5nsm/data", "sft",
            [d / "sft_train_noshortmit.jsonl"], check_v5nsm(sums_nsm, main), report=asm,
            extras=[(sums_nsm, "sft_stage2/v5nsm/source_jsonl_SHA256SUMS")],
            stat_cols=stats, stat_limit=100, unique=None, rows=79968,
            title="CyberCTI SFT Stage 2 v5 without the short-reasoning mitigation rows (ablation)",
            blurb=("`sft_stage2_v5` minus 5,711 mitigation rows with short reasoning. It is the data of the "
                   "ablation run `scaleup_sft_stage2_v5nsm_ep2_full`, which also trains "
                   "`sft_stage2_v5_cc_by_sa`. Kept rows are the `sft_stage2_v5` rows byte for byte, in order."),
            terms=V5_TERMS, facts=v5nsm_facts,
            note="Source JSONL is a drop-only subset of the sft_stage2_v5 source (checked before conversion)."),
    }


def rl_v5_sums(out: Path) -> Path:
    """SHA256SUMS of the RL v5 select output. rl_v5/train has none, so it is written with sha256sum into the
    push staging folder and checked against the source file and select_report.json before conversion."""
    return out / "hub_staging/rlvr_v5/source/SHA256SUMS"


def rl_v5_specs(out: Path) -> dict[str, Spec]:
    """RL v5 train items (Dec 12), the file the RL v5 GRPO and SDPG runs read. Same pool, schema, check and
    licences as rlvr_v3. Nothing is read here."""
    rl = out / "rl_v5/train"
    sums = rl_v5_sums(out)
    return {
        "rlvr_v5": Spec(
            "rlvr_v5", SFT_REPO, "rlvr/v5", "rlvr/v5/data", "rlvr", [rl / "train_items.jsonl"],
            both(check_sums(sums), check_rl_v3(rl / "select_report.json")), report=rl / "select_report.json",
            extras=[(rl / "select_report.json", "rlvr/v5/select_report.json"),
                    (sums, "rlvr/v5/source_jsonl_SHA256SUMS")],
            stat_cols=("task",), rows=3200,
            title="CyberCTI RLVR v5 train items",
            blurb=("The prompt items of the Stage 5 online RL runs v5 (Halo, "
                   "`configs/train/halo/scaleup_rl_v5_grpo.yaml` and `configs/train/halo/scaleup_rl_v5_sdpg.yaml`), "
                   "selected from the RL v3 pool by a hardness prescreen of the MT-v2 + SFT-v5 (S2 2 ep) checkpoint "
                   "(`scaleup_sft_stage2_v5_ep2_full/checkpoint-4060`): 8 samples per item, items whose sampled "
                   "rewards spread kept, taken in the stratum mix of the smoke run (`scripts/scaleup_rl_v3.py "
                   "select`). Slurm jobs: CTI prescreen 1930605, general prescreen 1930606, select 1930607. Same "
                   "columns as `rlvr_v3`; `bucket`, `source` and `answer` are null here because the trainer view "
                   "keeps only `id`, `task`, `prompt`, `reward_ref`, `base_n_pass` and `base_n`."),
            terms=("CTI prompts come from the CyberCTI Stage 3 train split; each item's `reward_ref` names the "
                   "licence of its source record (notices in the folder NOTICE.md). General prompts: "
                   "nvidia/Nemotron-Cascade-2-RL-data (ODC-By) and nvidia/Nemotron-Cascade-RL-Math (CC-BY-4.0). "
                   "Private; for the CyberCTI project only."),
            facts=rl_v3_facts),
    }


def check_v5(sums: Path, asm: Path, part: str) -> Callable[[Spec], list[str]]:
    """A v5 file (part "main" or "cc"): sha256 equals SHA256SUMS, rows by task equal assembly_report.json, and
    AnnoCTR text is in the cc part only."""

    def run(spec: Spec) -> list[str]:
        miss = [str(p) for p in (sums, asm, *spec.sources) if not p.exists()]
        if miss:
            return [f"{p} is missing" for p in miss]
        problems = check_sums(sums)(spec)
        node = json.loads(asm.read_text(encoding="utf-8"))[part]
        tasks, annoctr = collections.Counter(), 0
        for _, r in iter_rows(spec.sources):
            tasks[r["task"]] += 1
            annoctr += r["task"] == "t20" and "annoctr" in r["id"]
        want = {t: v["rows"] for t, v in node["tasks"].items()}
        if dict(tasks) != want:
            problems.append(f"{spec.config}: rows by task differ from {asm.name}")
        if part == "main" and annoctr:
            problems.append(f"{spec.config}: {annoctr} AnnoCTR rows in the main file (CC-BY-SA text)")
        if part == "cc" and annoctr != sum(tasks.values()):
            problems.append(f"{spec.config}: rows that are not AnnoCTR t20 rows in the CC-BY-SA file")
        return problems

    return run


def check_v5nsm(sums: Path, base: Path) -> Callable[[Spec], list[str]]:
    """The v5 ablation file: sha256 equals SHA256SUMS_noshortmit, it only drops lines of the v5 main file, and the
    dropped rows by `source` are exactly V5NSM_DROPPED."""

    def run(spec: Spec) -> list[str]:
        miss = [str(p) for p in (sums, base, *spec.sources) if not p.exists()]
        if miss:
            return [f"{p} is missing" for p in miss]
        problems = check_sums(sums)(spec)
        src = spec.sources[0]
        if is_drop_only(base, src) != _count(src):
            problems.append(f"{src}: not a drop-only subset of {base}")
        dropped = collections.Counter(r.get("source") for _, r in iter_rows([base]))
        dropped.subtract(collections.Counter(r.get("source") for _, r in iter_rows([src])))
        got = {k: v for k, v in dropped.items() if v}
        if got != V5NSM_DROPPED:
            problems.append(f"{src}: dropped rows by source {got}, expected {V5NSM_DROPPED}")
        return problems

    return run


def check_sums(sums: Path) -> Callable[[Spec], list[str]]:
    """Every source file is listed in the SHA256SUMS file under its basename with the same sha256."""

    def run(spec: Spec) -> list[str]:
        if not sums.exists():
            return [f"{sums} is missing"]
        want = _sums(sums)
        return [f"{f.name}: " + ("not listed in " + sums.name if f.name not in want
                                 else f"sha256 differs from {sums.name}")
                for f in spec.sources if f.name not in want or sha256_file(f) != want[f.name]]

    return run


def _lines(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as fh:
        for ln in fh:
            if ln.strip():
                yield ln


def is_drop_only(base: Path, derived: Path) -> int:
    """Number of derived lines that appear in base, in order, byte for byte (greedy match). Equals the
    derived row count exactly when the derived file only dropped lines of base."""
    it = _lines(derived)
    want = next(it, None)
    kept = 0
    for ln in _lines(base):
        if want is not None and ln == want:
            kept += 1
            want = next(it, None)
    return kept


def _count(path: Path) -> int:
    return sum(1 for _ in _lines(path))


def check_v3c(report: Path, sums: Path, part: str, base: Path) -> Callable[[Spec], list[str]]:
    """SFT Stage 2 v3c (part "main") or its AnnoCTR file (part "cc"): sha256 and rows equal report.json and the
    SHA256SUMS file, the report's input is the v3 file on the Hub (base, same sha256), and the file only drops
    lines of that file (so the v3 overlap gate, which names the v3 files, still covers it)."""

    def run(spec: Spec) -> list[str]:
        miss = [str(p) for p in (report, sums, base) if not p.exists()]
        if miss:
            return [f"{p} is missing" for p in miss]
        rep = json.loads(report.read_text(encoding="utf-8"))
        node = rep if part == "main" else rep["cc"]
        src = spec.sources[0]
        sha = sha256_file(src)
        problems = []
        if Path(node["output"]["path"]) != src:
            problems.append(f"{src}: not the output named by {report.name}")
        if sha != node["output"]["sha256"]:
            problems.append(f"{src}: sha256 differs from {report.name}")
        if _sums(sums).get(src.name) != sha:
            problems.append(f"{src.name}: sha256 differs from {sums.name}")
        if node["input"]["sha256"] != sha256_file(base):
            problems.append(f"{report.name}: input sha256 is not that of {base}")
        n = _count(src)
        if n != node["output"]["rows"]:
            problems.append(f"{src}: {n} rows, {report.name} says {node['output']['rows']}")
        if is_drop_only(base, src) != n:
            problems.append(f"{src}: not a drop-only subset of {base}")
        return problems

    return run


def check_postcut(report: Path) -> Callable[[Spec], list[str]]:
    """A post-cutoff filtered mid-training folder: each shard is a drop-only copy of the same-named shard of the
    report's src_dir, and the rows kept equal the report (its outputs map is checked by check_sums)."""

    def run(spec: Spec) -> list[str]:
        if not report.exists():
            return [f"{report} is missing"]
        rep = json.loads(report.read_text(encoding="utf-8"))
        problems = []
        if rep.get("git_dirty"):
            problems.append(f"{report.name}: built on a dirty tree")
        total = 0
        for f in spec.sources:
            base = Path(rep["src_dir"]) / f.name
            if not base.exists():
                problems.append(f"{base} is missing")
                continue
            n = _count(f)
            total += n
            if is_drop_only(base, f) != n:
                problems.append(f"{f}: not a drop-only subset of {base}")
            if rep["sources"].get(f.name) != sha256_file(base):
                problems.append(f"{base}: sha256 differs from {report.name}")
        if total != rep["rows_kept"]:
            problems.append(f"{total} rows in the shards, {report.name} says {rep['rows_kept']}")
        return problems

    return run


def check_split(report: Path, base: Path) -> Callable[[Spec], list[str]]:
    """The split Stage 1 file: its report's input is the v3 Stage 1 file on the Hub (same sha256) and its row
    count matches."""

    def run(spec: Spec) -> list[str]:
        if not report.exists() or not base.exists():
            return [f"{p} is missing" for p in (report, base) if not p.exists()]
        rep = json.loads(report.read_text(encoding="utf-8"))
        problems = []
        if rep["src_sha256"] != sha256_file(base):
            problems.append(f"{report.name}: src_sha256 is not that of {base}")
        if rep["outputs"].get(spec.sources[0].name) != sha256_file(spec.sources[0]):
            problems.append(f"{spec.sources[0].name}: sha256 differs from {report.name}")
        if _count(spec.sources[0]) != rep["rows_out"]:
            problems.append(f"{spec.sources[0]}: row count differs from {report.name} rows_out")
        if rep.get("git_dirty"):
            problems.append(f"{report.name}: built on a dirty tree")
        return problems

    return run


def check_v4(report: Path, sums: Path, base: Path) -> Callable[[Spec], list[str]]:
    """SFT Stage 2 v4: swap_report.json names this file (sha256, rows), its base is the v3c file, and its own
    byte-for-byte diff against the base passed (diff_ok). SHA256SUMS is checked when it exists."""

    def run(spec: Spec) -> list[str]:
        if not report.exists():
            return [f"{report} is missing"]
        rep = json.loads(report.read_text(encoding="utf-8"))
        src = spec.sources[0]
        sha = sha256_file(src)
        problems = []
        if Path(rep["v4"]["path"]) != src or rep["v4"]["sha256"] != sha:
            problems.append(f"{src}: not the v4 output of {report.name}")
        if _count(src) != rep["v4"]["rows"]:
            problems.append(f"{src}: row count differs from {report.name}")
        if rep["base"]["sha256"] != sha256_file(base):
            problems.append(f"{report.name}: base is not the v3c file {base}")
        if rep.get("diff_ok") is not True:
            problems.append(f"{report.name}: diff_ok is not true")
        if sums.exists() and _sums(sums).get(src.name) != sha:
            problems.append(f"{src.name}: sha256 differs from {sums.name}")
        return problems

    return run


def check_rl_v3(report: Path) -> Callable[[Spec], list[str]]:
    """RL v3 train items: select_report.json has no failed check, its train row count and the sha256 of
    train_items.jsonl match."""

    def run(spec: Spec) -> list[str]:
        if not report.exists():
            return [f"{report} is missing"]
        rep = json.loads(report.read_text(encoding="utf-8"))
        src = spec.sources[0]
        problems = []
        if rep.get("failed"):
            problems.append(f"{report.name}: failed checks {rep['failed']}")
        if rep["outputs"]["train_items.jsonl"]["sha256"] != sha256_file(src):
            problems.append(f"{src}: sha256 differs from {report.name}")
        if _count(src) != rep["train"]["rows"]:
            problems.append(f"{src}: row count differs from {report.name}")
        if rep.get("git_dirty"):
            problems.append(f"{report.name}: built on a dirty tree")
        return problems

    return run


def check_token_cap(tok: Path, asm: Path) -> Callable[[Spec], list[str]]:
    """A token-capped file: its sha256 matches token_cap_report.json, whose input is the assembled
    file named by assembly_report.json, unchanged."""

    def run(spec: Spec) -> list[str]:
        t = json.loads(tok.read_text(encoding="utf-8"))
        a = json.loads(asm.read_text(encoding="utf-8"))
        problems = []
        if sha256_file(spec.sources[0]) != t["output"]["sha256"]:
            problems.append(f"{spec.sources[0]}: sha256 differs from token_cap_report.json")
        if t["input"]["sha256"] != a["output"]["sha256"]:
            problems.append("token_cap_report input is not the assembly_report output")
        if sha256_file(Path(a["output"]["path"])) != a["output"]["sha256"]:
            problems.append("the assembled file changed since the assembly")
        if t.get("git_dirty") or a.get("git_dirty"):
            problems.append("assembly or token cap ran on a dirty tree")
        return problems

    return run


def check_assembly(asm: Path) -> Callable[[Spec], list[str]]:
    """An assembled file used as it is (no token cap): it is the output that assembly_report.json
    names, with the same sha256 and row count, built on a clean tree."""

    def run(spec: Spec) -> list[str]:
        if not asm.exists():
            return [f"{asm} is missing"]
        a = json.loads(asm.read_text(encoding="utf-8"))
        problems = []
        if len(spec.sources) != 1:
            return [f"{spec.config}: expected one source file"]
        src = spec.sources[0]
        if Path(a["output"]["path"]) != src:
            problems.append(f"{src}: not the output named by {asm}")
        if sha256_file(src) != a["output"]["sha256"]:
            problems.append(f"{src}: sha256 differs from {asm.name}")
        with open(src, "rb") as fh:
            n = sum(1 for ln in fh if ln.strip())
        if n != a["counts"]["rows"]:
            problems.append(f"{src}: {n} rows, {asm.name} says {a['counts']['rows']}")
        if a.get("git_dirty"):
            problems.append("the assembly ran on a dirty tree")
        return problems

    return run


def zero_overlap(path: Path) -> Callable[[Spec], list[str]]:
    """The stage overlap report must exist and say "zero_overlap": true."""

    def run(spec: Spec) -> list[str]:
        if not path.exists():
            return [f"{path} is missing"]
        if json.loads(path.read_text(encoding="utf-8")).get("zero_overlap") is not True:
            return [f"{path}: zero_overlap is not true"]
        return []

    return run


def overlap_lists(path: Path) -> Callable[[Spec], list[str]]:
    """The overlap report must name the source file and its current row count."""

    def run(spec: Spec) -> list[str]:
        if not path.exists():
            return [f"{path} is missing"]
        ov = json.loads(path.read_text(encoding="utf-8"))
        problems = []
        for src in spec.sources:
            keys = [k for k, p in (ov.get("files") or {}).items() if Path(p) == src]
            if len(keys) != 1:
                problems.append(f"{src}: not checked by {path.name}")
                continue
            with open(src, "rb") as fh:
                n = sum(1 for ln in fh if ln.strip())
            if (ov.get("rows") or {}).get(keys[0]) != n:
                problems.append(f"{src}: {n} rows, {path.name} checked {(ov.get('rows') or {}).get(keys[0])}")
        return problems

    return run


def both(*checks: Callable[[Spec], list[str]]) -> Callable[[Spec], list[str]]:
    return lambda spec: [p for c in checks for p in c(spec)]


# ---------------------------------------------------------------------------- conversion


def iter_rows(paths: list[Path]) -> Iterator[tuple[int, dict]]:
    """(byte length, row) per line; iterates the file handle (U+2028 inside text is not a line end)."""
    for p in paths:
        with open(p, "rb") as fh:
            for raw in fh:
                if raw.strip():
                    yield len(raw), json.loads(raw)


def check_row(r: dict, names: set[str], spec: Spec) -> None:
    extra = set(r) - names
    if extra:
        raise SystemExit(f"{spec.config}: row {r.get('id')!r} has keys outside the schema: {sorted(extra)}")
    if not isinstance(r.get("id"), str) or not r["id"]:
        raise SystemExit(f"{spec.config}: a row has no string id")
    for col in MSG_COLS:
        for m in r.get(col) or []:
            if set(m) - MSG_KEYS:
                raise SystemExit(f"{spec.config}: row {r['id']} {col} turn keys {sorted(set(m) - MSG_KEYS)}")


def canon(o):
    """Drop None values recursively, so an absent key and a null compare equal."""
    if isinstance(o, dict):
        return {k: canon(v) for k, v in o.items() if v is not None}
    if isinstance(o, list):
        return [canon(x) for x in o]
    return o


def scan(spec: Spec, schema) -> dict:
    """Pass 1: keys, unique keys, line sizes and the stats the cards use."""
    names = set(schema.names)
    sizes, ids, keys = [], set(), set()
    dup_ids = 0
    stats = {c: collections.Counter() for c in spec.stat_cols}
    cross = {f"{a}|{b}": collections.Counter() for a, b in spec.cross}
    api = collections.Counter()
    for n, r in iter_rows(spec.sources):
        check_row(r, names, spec)
        dup_ids += r["id"] in ids
        ids.add(r["id"])
        if spec.unique:
            k = tuple(r.get(c) for c in spec.unique)
            if k in keys:
                raise SystemExit(f"{spec.config}: duplicate {spec.unique} {k}")
            keys.add(k)
        sizes.append(n)
        for c in spec.stat_cols:
            stats[c][str(r.get(c))] += 1
        for a, b in spec.cross:
            cross[f"{a}|{b}"][f"{r.get(a)}|{r.get(b)}"] += 1
        if r.get("source_api") is not None:
            api[r["source_api"]] += 1
    return {
        "sizes": sizes,
        "rows_sharing_an_earlier_id": dup_ids,
        "stats": {c: dict(v.most_common()) for c, v in stats.items()},
        "cross": {k: dict(v.most_common()) for k, v in cross.items()},
        "source_api": dict(api.most_common()),
    }


def plan_shards(sizes: list[int], ratio: float, target: int) -> list[int]:
    """Row index where each shard starts, splitting the JSONL bytes evenly over
    round(compressed estimate / target) shards (at least one)."""
    total = sum(sizes)
    n = max(1, round(total / ratio / target))
    starts, cum, k = [0], 0, 1
    for i, s in enumerate(sizes):
        if k < n and cum >= k * total / n:
            starts.append(i)
            k += 1
        cum += s
    return starts


def convert(spec: Spec, schema, dest: Path, target: int) -> dict:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq

    sc = scan(spec, schema)
    sizes = sc.pop("sizes")
    probe, probe_bytes = [], 0
    for n, r in iter_rows(spec.sources):
        probe.append(r)
        probe_bytes += n
        if len(probe) >= 20000:
            break
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(probe, schema=schema), buf, compression="zstd")
    ratio = probe_bytes / len(buf.getvalue())
    starts = plan_shards(sizes, ratio, target)
    n = len(starts)
    dest.mkdir(parents=True, exist_ok=True)
    files = [dest / f"train-{i:05d}-of-{n:05d}.parquet" for i in range(n)]
    for f in files:
        if f.exists():
            raise SystemExit(f"{f} exists; refusing to overwrite")
    ends = starts[1:] + [len(sizes)]
    rows_iter = iter_rows(spec.sources)
    for f, a, b in zip(files, starts, ends):
        with pq.ParquetWriter(f, schema, compression="zstd") as w:
            batch = []
            for _ in range(b - a):
                batch.append(next(rows_iter)[1])
                if len(batch) == ROW_GROUP:
                    w.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch = []
            if batch:
                w.write_table(pa.Table.from_pylist(batch, schema=schema))
    if next(rows_iter, None) is not None:
        raise SystemExit(f"{spec.config}: rows left after the last shard")
    verify = verify_parquet(spec, files)
    return {
        "rows": len(sizes),
        "jsonl_bytes": sum(sizes),
        "compression_ratio_probe": round(ratio, 3),
        "shards": [{"file": f.name, "rows": b - a, "bytes": f.stat().st_size,
                    "sha256": sha256_file(f)} for f, a, b in zip(files, starts, ends)],
        "verify": verify,
        **sc,
    }


def verify_parquet(spec: Spec, files: list[Path]) -> dict:
    """Pass 3: the Parquet rows equal the JSONL rows in order (nulls and absent keys equal)."""
    import pyarrow.parquet as pq

    src = iter_rows(spec.sources)
    n = bad = 0
    first_bad = []
    meta_rows = 0
    for f in files:
        pf = pq.ParquetFile(f)
        meta_rows += pf.metadata.num_rows
        for b in pf.iter_batches(batch_size=ROW_GROUP):
            for got in b.to_pylist():
                item = next(src, None)
                if item is None:
                    raise SystemExit(f"{spec.config}: Parquet has more rows than the JSONL")
                want = item[1]
                n += 1
                if got["id"] != want["id"] or canon(got) != canon(want):
                    bad += 1
                    if len(first_bad) < 5:
                        first_bad.append(want["id"])
    if next(src, None) is not None:
        raise SystemExit(f"{spec.config}: JSONL has more rows than the Parquet")
    out = {"rows_compared": n, "rows_in_parquet_metadata": meta_rows, "mismatches": bad,
           "first_mismatch_ids": first_bad, "id_order_and_rows_equal": bad == 0 and meta_rows == n}
    if not out["id_order_and_rows_equal"]:
        raise SystemExit(f"{spec.config}: Parquet differs from the JSONL: {out}")
    return out


def stage_config(spec: Spec, schema, repo_dir: Path, target: int, commit: str, dirty: bool) -> dict:
    """Convert once; a later run reuses the staged shards after a sha256 check."""
    dest = repo_dir / spec.folder
    conv_path = dest / "conversion.json"
    src = [{"file": str(p), "sha256": sha256_file(p)} for p in spec.sources]
    if conv_path.exists():
        conv = json.loads(conv_path.read_text(encoding="utf-8"))
        if conv["sources"] != src:
            raise SystemExit(f"{spec.config}: the sources changed since staging ({conv_path})")
        for s in conv["shards"]:
            if sha256_file(dest / s["file"]) != s["sha256"]:
                raise SystemExit(f"{spec.config}: staged {s['file']} changed since conversion")
        return conv
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} holds files but no conversion.json; stage into a new --staging")
    conv = convert(spec, schema, dest, target)
    conv = {"config": spec.config, "repo": spec.repo, "folder": spec.folder, "sources": src,
            "schema": schema.to_string(show_schema_metadata=False),
            "script": "scripts/scaleup_push_hub.py", "git_commit": commit, "git_dirty": dirty,
            **conv}
    conv_path.write_text(json.dumps(conv, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return conv


# ---------------------------------------------------------------------------- README editing


FM = re.compile(r"\A---\n(.*?\n)---\n", re.DOTALL)
TOP_KEY = re.compile(r"^([A-Za-z_][\w-]*):", re.MULTILINE)


def config_yaml(entries: list[tuple[str, str]]) -> str:
    return "".join(
        f"- config_name: {name}\n  data_files:\n  - split: train\n    path: {folder}/*.parquet\n"
        for name, folder in entries
    )


def add_configs(readme: str, entries: list[tuple[str, str]], section: str) -> str:
    """Add configs to the README's YAML front matter and append a section; everything else in the
    README is kept byte for byte (checked)."""
    m = FM.match(readme)
    if not m:
        raise SystemExit("the root README has no YAML front matter")
    fm, body = m.group(1), readme[m.end():]
    old = yaml.safe_load(fm) or {}
    old_cfg = old.get("configs") or []
    have = {c["config_name"] for c in old_cfg}
    clash = [n for n, _ in entries if n in have]
    if clash:
        raise SystemExit(f"configs already on the Hub: {clash}")
    if "configs" in old:
        keys = TOP_KEY.findall(fm)
        if keys[-1] != "configs":
            raise SystemExit("configs is not the last front matter key; edit the README by hand")
        new_fm = fm + config_yaml(entries)
    else:
        new_fm = fm + "configs:\n" + config_yaml(entries)
    new_body = body.rstrip("\n") + "\n\n" + section.strip("\n") + "\n"
    out = "---\n" + new_fm + "---\n" + new_body
    new = yaml.safe_load(FM.match(out).group(1))
    if {k: v for k, v in new.items() if k != "configs"} != {k: v for k, v in old.items() if k != "configs"}:
        raise SystemExit("README front matter changed beyond configs")
    want = old_cfg + [{"config_name": n, "data_files": [{"split": "train", "path": f"{f}/*.parquet"}]}
                      for n, f in entries]
    if new["configs"] != want:
        raise SystemExit("README configs did not come out as planned")
    if not out[FM.match(out).end():].startswith(body.rstrip("\n")):
        raise SystemExit("README body changed")
    return out


# ---------------------------------------------------------------------------- cards


def _n(x: int) -> str:
    return f"{x:,}"


def _table(head: tuple[str, ...], rows: list[tuple]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _files(spec: Spec, conv: dict) -> str:
    return "\n".join(f"- `{spec.folder}/{s['file']}`: {_n(s['rows'])} rows, sha256 `{s['sha256']}`"
                     for s in conv["shards"])


GOV_WEB = ("web:cisa.gov", "web:media.defense.gov", "web:nsa.gov", "web:ic3.gov", "web:hhs.gov")


def web_split(conv: dict) -> dict:
    """Rows of web sources by tier and form; Tier-2 (non-government) rows must all be synthesis."""
    t1, t2 = collections.Counter(), collections.Counter()
    for key, n in conv["cross"]["source|form"].items():
        src, form = key.split("|", 1)
        if src.startswith("web:"):
            (t1 if src in GOV_WEB else t2)[form] += n
    if set(t2) - {"synthesis"}:
        raise SystemExit(f"Tier-2 web rows in forms other than synthesis: {dict(t2)}")
    if t1.get("synthesis"):
        raise SystemExit(f"Tier-1 web rows in synthesis form: {dict(t1)}")
    return {"tier1": dict(t1), "tier2": dict(t2)}


def midtrain_card(items: list[tuple[Spec, dict]]) -> str:
    reps = {s.config: json.loads(s.report.read_text(encoding="utf-8")) for s, _ in items}
    rep = next(iter(reps.values()))
    for s, c in items:
        r = reps[s.config]
        if r["rows"] != c["rows"]:
            raise SystemExit(f"{s.config}: report rows {r['rows']} but {c['rows']} rows converted")
        if r["rows_by_source"] != rep["rows_by_source"] or r["rows_by_form"] != rep["rows_by_form"]:
            raise SystemExit("the configs do not share the same domain rows")
    webs = [web_split(c) for _, c in items]
    web = webs[0]
    cfg_rows = []
    for s, c in items:
        r = reps[s.config]
        share = r.get("general_token_share")
        rule = (f"general replies capped at {share:.0%} of reply characters, the same fraction from "
                "every domain" if share else "all general replay rows")
        cfg_rows.append((f"`{s.config}`", f"`{s.folder}/`", _n(c["rows"]), _n(r["rows_by_part"]["corpus"]),
                         _n(r["rows_by_part"]["general"]), len(c["shards"]), rule))
    src_rows = [(f"`{k}`", _n(v)) for k, v in rep["rows_by_source"].items()]
    gen_rows = [(d, *(_n(reps[s.config]["general_by_domain"].get(d, 0)) for s, _ in items))
                for d in next(iter(reps.values()))["general_by_domain"]]
    drop_in = [i for i in rep["inputs"] if "drop_ids" in i["file"]]
    drop_ids = drop_in[0]["ids"] if drop_in else None
    dropped = ", ".join(f"{k} {_n(v)}" for k, v in rep["dropped_by_seed_judge"].items())
    prov = "\n".join(
        f"- `{s.config}`: built by `scripts/scaleup_midtrain_v2_mix.py` at git "
        f"`{reps[s.config]['git_commit'][:7]}` (dirty: {str(reps[s.config]['git_dirty']).lower()}), "
        f"seed {reps[s.config]['seed']}; Parquet by `scripts/scaleup_push_hub.py` at git "
        f"`{c['git_commit'][:7]}`; source JSONL sha256 in `{s.folder}/conversion.json`."
        for s, c in items
    )
    files = "\n".join(_files(s, c) for s, c in items)
    lic = sorted({k for s, c in items for k in c["stats"]["license"] if k != "None"})
    return f"""# CyberCTI mid-training v2

Chat-form mid-training rows for the CyberCTI model (Gemma 4 26B-A4B base). Private; for the
CyberCTI project only. Load a config with
`datasets.load_dataset("{MIDTRAIN_REPO}", "<config>", split="train")`.

{_table(("Config", "Folder", "Rows", "Domain rows", "General rows", "Parquet files", "General replay"), cfg_rows)}

Both configs hold the same {_n(rep["rows_by_part"]["corpus"])} domain rows; they differ only in how
many general replay rows they keep. `midtrain_v2_g30` is the file the current mid-training run
uses (`configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml`). Rows are in the order of the
source JSONL (a seeded sha256 of the id), shard by shard.

## What the rows are

- Domain rows (`form` lesson, qa, paraphrase, synthesis): a short user request built from the
  record title and the form (fixed phrasings chosen by a seeded hash; `phrasing` is the index)
  and, as the assistant reply, a rewrite of one train-split security record by Gemma 4
  (`{GEMMA}`, thinking off, temperature 1.0).
- General replay rows (`form` general, `domain` set): conversations from
  `nvidia/Nemotron-Cascade-2-SFT-Data` (revision `9f36020`) with their own replies, `<think>`
  blocks removed, kept as they are otherwise (some are multi-turn, some have tool turns). They
  are under the NVIDIA Open Model License (`license` column), not Apache-2.0.
- Every row has `reasoning_effort` "off" and no `reasoning` text.

## Columns

`id`, `messages` (list of `{{role, content, reasoning}}`; roles system, user, assistant, tool;
`reasoning` is always null here), `reasoning_effort`, `source`, `source_id`, `form`, `title`
(empty on general rows), `phrasing` (int, null on general rows), `domain` (null on domain rows),
`license` (null on domain rows). All configs share this schema.

## Domain rows by source

{_table(("Source", "Rows"), src_rows)}

Rows by form: {", ".join(f"{k} {_n(v)}" for k, v in rep["rows_by_form"].items())}.

## General replay rows by domain

{_table(("Domain", *(s.config for s, _ in items)), gen_rows)}

## Web rows

Tier-1 web rows come from US government pages ({", ".join(g.removeprefix("web:") for g in GOV_WEB)}) and
are direct rewrites ({", ".join(f"{k} {_n(v)}" for k, v in web["tier1"].items())}). Tier-2 web
rows come from vendor CTI blogs and are synthesis only ({_n(sum(web["tier2"].values()))} rows,
checked: no Tier-2 row has another form). The reply is a fact list (actors, tools, targets,
techniques, CVEs, observed behaviour, advice) and a short lesson that Gemma wrote from the page,
not a rewrite of it, and the vendor page text itself is in no row (Tier-2 policy in
docs/decisions.md). The user request names the page title. Replies were not checked separately
for phrases copied from the page. The crawled pages stay local and are not in this repo.

## Checks

- Every rewrite passed `scripts/stage4_midtrain_filter.py`: normal stop and a minimum length;
  every ATT&CK, CWE, CAPEC, CVE and mitigation ID in the rewrite must be allowed by its seed
  record; any word 13-gram shared with a benchmark file or a CTI test item removes the row;
  exact and near duplicates (MinHash, Jaccard 0.8) removed.
- Seed judge: Gemma judged the NIST text and RedSage-CFW seeds and marked
  {_n(drop_ids) if drop_ids else "some"} of them DROP (mostly tables of contents, reference lists,
  fragments and generic pages); every row of a dropped seed was removed before mixing:
  {dropped} rows.
- The 150,000 general replay rows come from a Nemotron-Cascade-2 pool split across the stages
  in the order RLVR v2, SFT Stage 2, SFT Stage 1, mid-training; the split passed a zero-overlap
  gate (no exact prompt shared between stages, no exact or 13-gram overlap with the benchmark and
  test blocklist).
- Conversion: the Parquet rows were read back and compared with the JSONL row by row (same ids
  in the same order, same values; an absent optional key is null here).

## Files

{files}
- `midtrain/v2/<config>/report.json`: the mix report (rows by part, source, form, domain;
  input and output sha256).
- `midtrain/v2/<config>/conversion.json`: source JSONL sha256, Parquet shards, schema and the
  read-back check.
- `midtrain/v2/NOTICE.md`: licence notices of the v2 sources.

## Provenance

{prov}

## Licences

Model outputs of Gemma 4 (Apache-2.0) rewriting third-party records; each domain row keeps the
licence of its seed source (`source` column): NVD (US government work; CVE text under the CVE
Terms of Use), MITRE ATT&CK, CWE and CAPEC (MITRE Terms of Use), MITRE ATLAS (Apache-2.0),
GitHub Advisory Database (CC-BY-4.0, attribution required), NIST publications (US government
work; `nist_cybersecurity_training` from a CC0-1.0 dataset of NIST text, `redsage_dump_nist_publications`
from RedSage-Dump), RedSage-CFW (ODC-By), Splunk security_content (Apache-2.0), Azure Sentinel
(MIT), Atomic Red Team (MIT), MISP galaxy (CC0-1.0 or BSD-2-Clause), OSSEM-DD (MIT), CISA
advisories and Tier-1 web pages (US government works only), Tier-2 web pages (facts only, no
vendor text). General replay rows: {", ".join(lic) or "NVIDIA Open Model License"} (NVIDIA Open
Model License). Notices and licence texts are in `midtrain/v2/NOTICE.md`. Private; for the
CyberCTI project only.
"""


def rlvr_card(items: list[tuple[Spec, dict]]) -> str:
    (s, c), = items
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["rows"]["total"] != c["rows"]:
        raise SystemExit("rlvr: report rows differ from the converted rows")
    tasks = [(t, _n(n)) for t, n in rep["by_task"].items()]
    srcs = [(f"`{k}`", _n(v)) for k, v in rep["by_source"].items()]
    return f"""# CyberCTI RLVR v2 items

Prompt items for the Stage 5 online RL run (Halo online GRPO or SDPG) with a verifiable reward.
Private; for the CyberCTI project only. Load with
`datasets.load_dataset("{SFT_REPO}", "{s.config}", split="train")`.

{_n(c["rows"])} rows ({_n(rep["rows"]["cti"])} CTI, {_n(rep["rows"]["general"])} general), built by
`scripts/scaleup_build_rlvr_v2.py` at git `{rep["git_commit"][:7]}` (dirty:
{str(rep["git_dirty"]).lower()}), seed {rep["seed"]}. Rows are in the order of the source file
(shuffled by sha256 of seed, split and id). Build notes: `rlvr/v2/build_notes.md`; counts,
inputs and output sha256: `rlvr/v2/rlvr_v2_report.json`.

## Columns

`id`, `task`, `bucket`, `source`, `prompt` (list of `{{role, content, reasoning}}`; system and
user turns; `reasoning` is always null), `answer` (gold answer text), `reward_ref` (a JSON
string, kept as a string: the reward kind and gold the reward function reads; for CTI rows the
whole Stage 3 item), `base_n_pass` and `base_n` (passes of the base model out of `base_n`
samples, null when not sampled).

{_table(("Task", "Rows"), tasks)}

{_table(("Source", "Rows"), srcs)}

## Checks

No duplicate id or normalised prompt; no id or prompt overlap with SFT Stage 1, Stage 1
CC-BY-SA and Stage 2; every CTI gold scores 1.0 through the reward path; every general gold
written in its stated form scores 1.0 and a wrong answer scores 0 (details in build_notes.md).
The Parquet rows were read back and compared with the JSONL row by row. The whole file is one
Parquet shard below 100 MB.

## Files

{_files(s, c)}
- `rlvr/v2/data/conversion.json`: source JSONL sha256 (`{c["sources"][0]["sha256"]}`), schema
  and the read-back check.

## Licences

CTI prompts come from the CyberCTI Stage 3 train split; each item's `reward_ref` names the
licence of its source record (CVE Terms of Use, MITRE ATT&CK, CWE and CAPEC Terms of Use and
others, notices in `rlvr/v2/NOTICE.md`). General prompts: `nvidia/Nemotron-Cascade-2-RL-data`
(ODC-By) and `nvidia/Nemotron-Cascade-RL-Math` (CC-BY-4.0). Private; for the CyberCTI project
only.
"""


EXTRA_NOTICES = {
    "midtrain/v2": """
# Scale-up v2 sources

The sections above cover MITRE ATT&CK, CVE, CWE and CAPEC. Mid-training v2 adds:

- GitHub Advisory Database (github/advisory-database, github-reviewed advisories at commit
  6e39c2a): CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/. Copyright GitHub, Inc.
  Rows from it are Gemma rewrites of the advisory text with code and proof-of-concept sections
  removed.
- RedSage-CFW (RISys-Lab/RedSage-CFW, revision 52b393c): ODC-By 1.0,
  https://opendatacommons.org/licenses/by/1-0/. Common Crawl derived web text; rows are Gemma
  rewrites of pages the seed judge kept.
- nvidia/Nemotron-Cascade-2-SFT-Data (revision 9f36020), general replay rows: Licensed by NVIDIA
  Corporation under the NVIDIA Open Model License,
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/.
  These rows are not relabelled Apache-2.0.
- MITRE ATLAS (mitre-atlas/atlas-data): Apache-2.0. Copyright The MITRE Corporation.
- MISP galaxy (MISP/misp-galaxy, threat-actor, ransomware, tool and exploit-kit clusters):
  CC0-1.0 or BSD-2-Clause. The malpedia cluster is not used.
- OSSEM-DD (OTRF/OSSEM-DD): MIT. Copyright the OSSEM project contributors.
- nist_cybersecurity_training (ethanolivertroy/nist-cybersecurity-training): CC0-1.0; the text is
  from NIST publications, US government work.
- RedSage-Dump nist_publications and CISA advisories: US government works (17 U.S.C. 105). Only
  CISA advisories by a US agency alone are used.
- Tier-1 web pages (cisa.gov, media.defense.gov, nsa.gov, ic3.gov, hhs.gov): US government works.
- Tier-2 web pages (vendor CTI blogs): only facts were taken; the replies are Gemma syntheses and
  carry no vendor text. The pages are not published.
- Splunk security_content (Apache-2.0), Azure Sentinel (MIT), Atomic Red Team (MIT), as in v1.
- Gemma 4 (google/gemma-4-26B-A4B-it) outputs: Apache-2.0.
""",
    "rlvr/v2": """
# RLVR v2 general prompts

- nvidia/Nemotron-Cascade-2-RL-data (IF-RL, multi-domain-RL, MOPD): ODC-By 1.0,
  https://opendatacommons.org/licenses/by/1-0/. Made available by NVIDIA Corporation.
- nvidia/Nemotron-Cascade-RL-Math: CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/.
  Copyright NVIDIA Corporation.
""",
}

def nebius_text(items: list[tuple[Spec, dict]]) -> str:
    rows = {s.config: c["source_api"].get("nebius", 0) for s, c in items if c["source_api"].get("nebius")}
    if not rows:
        return ""
    where = ", ".join(f"{_n(n)} in `{k}`" for k, n in rows.items())
    return (
        f"**Publishing restriction:** teacher rows with `source_api` equal to `nebius` ({where}) came "
        "through the Nebius Token Factory API, whose terms limit unmarked output to internal use. "
        "They carry a publishing restriction and must not be made public; this repo stays private, "
        "and any public release must drop these rows first.\n"
    )


def _version(spec: Spec) -> str:
    return spec.group.rsplit("/", 1)[1]


def _split_cc(items: list[tuple[Spec, dict]]) -> tuple[list, list]:
    return ([(s, c) for s, c in items if s.licence != "cc-by-sa-4.0"],
            [(s, c) for s, c in items if s.licence == "cc-by-sa-4.0"])


def api_counts(c: dict) -> str:
    """Rows by source_api as counted from the data; nebius and mistral are always shown."""
    api = dict(c["source_api"])
    parts = [f"nebius {_n(api.pop('nebius', 0))}", f"mistral {_n(api.pop('mistral', 0))}"]
    parts += [f"{k} {_n(v)}" for k, v in api.items()]
    parts.append(f"null {_n(c['rows'] - sum(c['source_api'].values()))}")
    return ", ".join(parts)


T20_ORIGIN = re.compile(r"^t20_train_(.*?)_train")


def t20_origins(spec: Spec) -> dict[str, int]:
    """t20 rows by the dataset named in the item id (annoctr, azerg_annoctrplus, azerg, cyner)."""
    out = collections.Counter()
    for _, r in iter_rows(spec.sources):
        if r.get("task") == "t20":
            m = T20_ORIGIN.match(r["id"])
            out[m.group(1) if m else "other"] += 1
    return dict(out.most_common())


def _counts(d: dict) -> str:
    return ", ".join(f"{k} {_n(v)}" for k, v in d.items())


def _same(a: dict, b: dict, what: str) -> None:
    if {str(k): v for k, v in a.items()} != {str(k): v for k, v in b.items()}:
        raise SystemExit(f"{what}: counted {a}, report says {b}")


def sft_stage2_card(items: list[tuple[Spec, dict]]) -> str:
    """Stage 2 card. The v3a text is on the Hub and stays byte for byte; later versions add the
    version notes, a column with the previous version's rows, the source_api counts and the
    AnnoCTR config."""
    main, ccs = _split_cc(items)
    (s, c), = main
    g, v = s.group, _version(s)
    legacy = v == "v3a"
    if legacy and ccs:
        raise SystemExit("v3a has no Stage 2 AnnoCTR config")
    tok = json.loads(s.report.read_text(encoding="utf-8"))
    asm_path = next(p for p, h in s.extras if h.endswith("assembly_report.json"))
    asm = json.loads(asm_path.read_text(encoding="utf-8"))
    ov_path = next(p for p, h in s.extras if h.endswith("overlap_id_check.json"))
    ov = json.loads(ov_path.read_text(encoding="utf-8"))
    if tok["output"]["rows"] != c["rows"]:
        raise SystemExit("sft_stage2: token_cap_report rows differ from the converted rows")
    _same(c["stats"]["task"], tok["rows_by_task"], f"{s.config} rows by task")
    tt = tok["trained_tokens"]
    by_task = tok["rows_by_task"]
    n_gen = sum(n for t, n in by_task.items() if t.startswith("general"))
    api = c["source_api"]
    terms = yaml.safe_load((ROOT / "configs/stage4_sft_v2.yaml").read_text(encoding="utf-8"))["teacher_terms"]
    cves = sum((asm.get("test_cve_in_prompt_removed") or {}).values())
    top = cc_text = cc_lic = cc_files = api_line = ""
    if legacy:
        tasks = [(t, _n(n), _n(tok["trained_tokens_by_task"].get(t, 0))) for t, n in by_task.items()]
        task_head: tuple[str, ...] = ("Task", "Rows", "Trained tokens")
        api_line = f"Teacher rows by API (`source_api`): {', '.join(f'{k} {_n(n)}' for k, n in api.items()) or 'none'}."
    else:
        pv, prev_path = s.previous
        prev = json.loads(prev_path.read_text(encoding="utf-8"))["rows_by_task"]
        task_head = ("Task", "Rows", f"{pv} rows", "Trained tokens")
        tasks = [(t, _n(by_task.get(t, 0)), _n(prev.get(t, 0)), _n(tok["trained_tokens_by_task"].get(t, 0)))
                 for t in sorted(set(by_task) | set(prev))]
        flat = {f"{t}|{src}": n for t, d in tok["rows_by_task_source"].items() for src, n in d.items()}
        _same(c["cross"]["task|source"], flat, f"{s.config} rows by task and source")
        t20_src = tok["rows_by_task_source"].get("t20", {})
        origins = t20_origins(s)
        conf = [(f"`{x.config}`", f"`{x.folder}/`", _n(y["rows"]), len(y["shards"]),
                 "CC-BY-SA-4.0 (share-alike)" if x.licence == "cc-by-sa-4.0" else "per source, below")
                for x, y in items]
        cc_name = f", `{ccs[0][0].config}`" if ccs else ""
        top = (
            f"This is SFT Stage 2 {v}, the version used for training. It differs from {pv} "
            f"(`sft_stage2_{pv}`, kept in `sft_stage2/{pv}/` for reference) in two ways. First, the "
            "extra t20 sampling rounds r6 (8 samples per permissive t20 item never sampled or with 0 of 4 correct) "
            f"and r6cc (4 samples per AnnoCTR item; those CC-BY-SA rows are a separate config{cc_name}). "
            "Second, the Stage 2 answer cap fix: t01 to t03 keep the 0.25 answer cap "
            f"({pv} used 0.20 by mistake). The task table below gives the rows of both versions.\n\n"
            f"{_table(('Config', 'Folder', 'Rows', 'Parquet files', 'Licence'), conf)}\n\n"
            "The main config:\n\n"
        )
        api_line = (
            f"Rows by `source_api`, counted from the data: {api_counts(c)} (null: Gemma 4 traces and "
            f"general rows). t20 rows by sampling round: {_counts(t20_src)}; by dataset in the item "
            f"id: {_counts(origins)}."
        )
        if ccs:
            (cs, cc), = ccs
            a = json.loads(cs.report.read_text(encoding="utf-8"))
            if a["counts"]["rows"] != cc["rows"]:
                raise SystemExit(f"{cs.config}: assembly rows differ from the converted rows")
            _same(cc["stats"]["task"], a["counts"]["by_task"], f"{cs.config} rows by task")
            _same(cc["stats"]["source"], a["counts"]["by_source"], f"{cs.config} rows by source")
            if a["counts"]["general"] or any(t.startswith("general") for t in cc["stats"]["task"]):
                raise SystemExit(f"{cs.config}: has general rows")
            teacher = sum(cc["source_api"].values())
            cc_or = t20_origins(cs)
            effort = {("null" if k == "None" else k): n for k, n in cc["stats"]["reasoning_effort"].items()}
            cc_text = f"""
## AnnoCTR config (CC-BY-SA-4.0)

`{cs.config}` (`{cs.folder}/`) holds {_n(cc["rows"])} Gemma 4 (`{GEMMA}`) reasoning traces
(sampling round r6cc, 4 samples per item) on t20 NER items whose text comes from AnnoCTR, which
is licensed CC-BY-SA-4.0. By dataset in the item id: {_counts(cc_or)} (`azerg_annoctrplus` is
the AZERG split built on AnnoCTR text). A trace is kept only on an exact entity match (the same
rule as the main config). It has no general rows{" and no teacher rows" if not teacher else ""}.
It is a separate config so that its share-alike terms do not reach the other rows: anything
built from it must be shared under CC-BY-SA-4.0 (see `{cs.folder}/LICENSE.md`). Assembly: config
`{a["config"]}`, git `{a["git_commit"][:7]}`, dirty: {str(a["git_dirty"]).lower()}, seed
{a["seed"]}; the word 13-gram check against every benchmark and CTI test file removed
{_n(a["decontam"]["rows_removed"])} rows; no token cap. An item can have more than one trace, so
{_n(cc["rows_sharing_an_earlier_id"])} rows share their `id` with an earlier row.

Rows by task: {_counts(cc["stats"]["task"])}. Rows by `source`: {_counts(cc["stats"]["source"])}.
Rows by `reasoning_effort`: {_counts(effort)}. Rows by `source_api`,
counted from the data: {api_counts(cc)}.
"""
            cc_files = (
                f"\n{_files(cs, cc)}\n- `{cs.folder}/assembly_report.json`: counts of every step; "
                f"`{cs.folder}/conversion.json`: source JSONL sha256, schema and the read-back check; "
                f"`{cs.folder}/LICENSE.md`: CC-BY-SA-4.0."
            )
            cc_lic = (" The AnnoCTR config holds AnnoCTR-derived rows under CC-BY-SA-4.0 (Lange et al., "
                      f"Bosch Center for AI; see `{cs.folder}/LICENSE.md`).")
        ovs = [h for _, h in s.extras if Path(h).name.startswith("overlap_v")]
        cc_files += "".join(
            f"\n- `{h}`: stage overlap check over RLVR v2 CTI items, both Stage 2 configs and both "
            "Stage 1 configs (zero_overlap true; also in the Stage 1 folder)." for h in ovs)
    return f"""# CyberCTI SFT Stage 2 {v}

Thinking-on SFT rows (Stage 2 of the two-stage SFT) for the CyberCTI model (Gemma 4 26B-A4B
base). Private; for the CyberCTI project only. Load with
`datasets.load_dataset("{SFT_REPO}", "{s.config}", split="train")`.

{nebius_text(items)}
{top}{_n(c["rows"])} rows ({_n(c["rows"] - n_gen)} CTI traces, {_n(n_gen)} general rows): the
token-capped file `{s.sources[0]}` (sha256 `{tok["output"]["sha256"]}`). General rows are held at
or below {float(tok["share"]):.0%} of trained tokens (assistant reply plus reasoning, Gemma
tokenizer): {_n(tt["total"])} trained tokens, {_n(tt["cti"])} CTI, general share
{tt["general_share"]:.1%}. The assembly it was cut from has {_n(asm["counts"]["rows"])} rows
(config `{asm["config"]}`, git `{asm["git_commit"][:7]}`, dirty: {str(asm["git_dirty"]).lower()},
seed {asm["seed"]}); the token cap ran at git `{tok["git_commit"][:7]}`. An item can have more
than one trace, so {_n(c["rows_sharing_an_earlier_id"])} rows share their `id` with an earlier row.

## Columns

`id`, `task`, `source` (sampling run and model), `sample_idx`, `messages` (list of
`{{role, content, reasoning}}`; `reasoning` is null on system and user turns and holds the
model's thinking on the assistant turn), `reasoning_effort`, `source_api` (teacher rows only:
the API that produced the reply), `hinted`. Absent values are null.

## How the rows were made

CTI rows: Gemma 4 26B-A4B (`{GEMMA}`) and teacher replies to frozen Stage 3 train items, kept
only when the task scorer accepts the reply, it stopped normally and has reasoning and an
answer; catalog-name, post-cutoff label and reference-block checks as in the Stage 4 SFT sets;
items of the RL lists and the RLVR v2 reserve never get a trace. General rows: Nemotron-Cascade-2
prompts answered by the same Gemma model with thinking on. Every row was checked with word
13-grams against every benchmark and CTI test file: {_n(asm["decontam"]["rows_removed"])} rows
removed; {_n(cves)} rows whose prompt names a CVE that a test or benchmark file names were removed.
Of the {ov["checked"]} rows with the most shared 13-grams when prompts are included,
{ov.get("different_record_ids", 0)} name different record IDs from the matched file,
{ov.get("no_record_id_in_prompt", 0)} have no record ID, {ov.get("not_in_output", 0)} were removed
anyway and {len(ov.get("shared") or [])} share a record ID.

{_table(task_head, tasks)}

{api_line}
{cc_text}
## Files

{_files(s, c)}
- `{g}/token_cap_report.json`, `assembly_report.json`, `overlap_id_check.json`: counts
  of every step.
- `{s.folder}/conversion.json`: source JSONL sha256, schema and the read-back check
  (every row compared with the JSONL).{cc_files}

## Licences

Prompts come from the CyberCTI Stage 3 train split (CVE Terms of Use, MITRE ATT&CK, CWE and
CAPEC Terms of Use; notices in `{g}/NOTICE.md`). Gemma 4 replies: Apache-2.0. General
prompts: nvidia/Nemotron-Cascade-2-SFT-Data (NVIDIA Open Model License). {terms}{cc_lic} Private; for the
CyberCTI project only.
"""


def sft_stage1_card(items: list[tuple[Spec, dict]]) -> str:
    """Stage 1 card; the v3a text stays byte for byte, later versions add the version notes."""
    rep = json.loads(items[0][0].report.read_text(encoding="utf-8"))
    outs = rep["outputs"]
    main, ccs = _split_cc(items)
    (s, _), = main
    (cs, _), = ccs
    g, v = s.group, _version(s)
    legacy = v == "v3a"
    conf = []
    for x, c in items:
        name = x.sources[0].name
        if outs[name]["rows"] != c["rows"]:
            raise SystemExit(f"{x.config}: report rows {outs[name]['rows']} but {c['rows']} converted")
        conf.append((f"`{x.config}`", f"`{x.folder}/`", _n(c["rows"]), len(c["shards"]),
                     "CC-BY-SA-4.0 (share-alike)" if x.licence == "cc-by-sa-4.0" else "per source, below"))
    fin = rep["final"]
    _same(main[0][1]["stats"]["task"],
          fin["by_task"], f"{s.config} rows by task")
    srcs = [(f"`{k}`", _n(n)) for k, n in fin["by_source"].items()]
    ov_hub = next(h for _, h in s.extras if Path(h).name.startswith("overlap_v"))
    ov_path = next(p for p, h in s.extras if h == ov_hub)
    ov = json.loads(ov_path.read_text(encoding="utf-8"))
    stage2 = f"SFT Stage 2 {v}" + ("" if "stage2_cc" not in (ov.get("checked_rows") or {})
                                   else " (main and AnnoCTR configs)")
    top = api_line = ""
    if legacy:
        tasks = [(t, _n(n)) for t, n in fin["by_task"].items()]
        task_head: tuple[str, ...] = ("Task", "Rows")
    else:
        pv, prev_path = s.previous
        prep = json.loads(prev_path.read_text(encoding="utf-8"))
        prev = prep["final"]["by_task"]
        task_head = ("Task", "Rows", f"{pv} rows")
        tasks = [(t, _n(fin["by_task"].get(t, 0)), _n(prev.get(t, 0)))
                 for t in sorted(set(fin["by_task"]) | set(prev))]
        p_main = prep["outputs"][s.sources[0].name]["rows"]
        p_cc = prep["outputs"][cs.sources[0].name]["rows"]
        cnt = {x.config: c for x, c in items}
        top = (
            f"This is SFT Stage 1 {v}, the version used for training. It is built with the same "
            f"rules as {pv} (`sft_stage1_{pv}`, kept in `sft_stage1/{pv}/` for reference; in Stage 1, "
            "t01 to t03 keep their 0.20 answer cap). Stage 1 leaves out every item that has a row in "
            f"SFT Stage 2, and Stage 2 {v} has more items than {pv}: the extra t20 sampling rounds r6 "
            "(8 samples per permissive t20 item) and r6cc (4 samples per AnnoCTR item), and the "
            "Stage 2 cap fix (t01 to t03 keep 0.25 there). So Stage 1 "
            f"{v} has {_n(cnt[s.config]['rows'])} rows in the main config ({pv}: {_n(p_main)}) and "
            f"{_n(cnt[cs.config]['rows'])} rows in the AnnoCTR config ({pv}: {_n(p_cc)}). The task table "
            "gives both versions.\n\n"
        )
        api_line = "\n\nRows by `source_api`, counted from the data: " + "; ".join(
            f"`{x.config}`: {api_counts(c)}" for x, c in items) + "."
    return f"""# CyberCTI SFT Stage 1 {v}

Concise thinking-off SFT rows (Stage 1 of the two-stage SFT) for the CyberCTI model (Gemma 4
26B-A4B base). Private; for the CyberCTI project only. Load a config with
`datasets.load_dataset("{SFT_REPO}", "<config>", split="train")`.

{_table(("Config", "Folder", "Rows", "Parquet files", "Licence"), conf)}

`{cs.config}` holds the AnnoCTR rows, licensed CC-BY-SA-4.0. It is a separate
config so that its share-alike terms do not reach the other rows: anything built from it must
be shared under CC-BY-SA-4.0 (see `{cs.folder}/LICENSE.md`).

{top}Built by `scripts/scaleup_build_sft_stage1.py` at git `{rep["git_commit"][:7]}` (dirty:
{str(rep["git_dirty"]).lower()}), seed {rep["seed"]}, cutoff {rep["cutoff"]}. Counts of every
step, drops per reason, inputs with sha256 and licences: `{g}/report.json`.

## Columns

`id`, `task`, `source`, `sample_idx`, `messages` (list of `{{role, content, reasoning}}`;
`reasoning` is null on every turn), `reasoning_effort` ("off"), `source_api` and `hinted`
(null here; kept so every SFT config has one schema).

## How the rows were made

- Gold rows: every frozen pre-cutoff Stage 3 train item of t01 to t19 outside the RL lists, the
  RLVR v2 reserve and the SFT Stage 2 items gives one row: the item's prompt and exactly the gold
  answer as the reply, no reasoning. Post-cutoff labels are dropped or relabelled to ATT&CK 17.1.
- Extra sources: catalog rows (ATT&CK 17.1, CWE, CAPEC), GitHub Advisory Database rows, t20 NER
  and t21 catalog MCQ rows, and general replay rows from nvidia/Nemotron-Cascade-2-SFT-Data with
  their own replies, thinking removed.
- Checks: word 13-grams against every benchmark and CTI test file, rows naming a held-out CVE or
  a GHSA ID named in a test or benchmark file dropped, exact duplicates dropped, D10 answer caps.
- Stage overlap check (`{ov_hub}`): zero_overlap is
  {str(ov.get("zero_overlap")).lower()}: no shared item ID or prompt in any pair of RLVR v2 (CTI
  items), {stage2} and the two Stage 1 files, over the rows checked
  ({", ".join(f"{k} {_n(n)}" for k, n in (ov.get("checked_rows") or {}).items())}).
- Conversion: the Parquet rows were read back and compared with the JSONL row by row.

{_table(("Source", "Rows"), srcs)}

{_table(task_head, tasks)}{api_line}

## Files

{chr(10).join(_files(x, c) for x, c in items)}
- `{g}/report.json` (build report), `{ov_hub}` (stage overlap
  check), `<folder>/conversion.json` (source JSONL sha256, schema, read-back check).

## Licences

{_table(("Source", "Licence"), [(f"`{k}`", x) for k, x in rep["licenses"].items()])}

Gemma 4 outputs are Apache-2.0; general replay rows stay under the NVIDIA Open Model License and
are not relabelled. Notices in `{g}/NOTICE.md`. Private; for the CyberCTI project only.
"""


def cc_by_sa_text(spec: Spec) -> str:
    """LICENSE.md of a CC-BY-SA folder. The Stage 1 v3a text is on the Hub and stays as it is."""
    detail = ("The rows are Gemma 4 reasoning traces on t20 NER items whose text comes from AnnoCTR.\n"
              if spec.group.startswith("sft_stage2/") else "")
    if spec.group == "sft_stage2/v5":
        detail = ("They are t20 NER rows: template rows built from the AnnoCTR train split gold (no model), and Gemma 4\n"
                  "reasoning traces on items of the AZERG AnnoCTRPlus split, which is built on AnnoCTR text.\n")
    return f"""# Licence of this folder

The rows in this folder (`{spec.config}`) are derived from AnnoCTR
(Lange et al., Bosch Center for AI), licensed under the Creative Commons Attribution-ShareAlike
4.0 International licence (CC-BY-SA-4.0), https://creativecommons.org/licenses/by-sa/4.0/.
{detail}The derived rows are shared under the same licence. Keep them apart from the other configs:
a dataset or model data file that includes them must also be shared under CC-BY-SA-4.0.
"""


_S2_NOTICE = """
# SFT Stage 2 {v} general prompts and teacher replies

- nvidia/Nemotron-Cascade-2-SFT-Data prompts: Licensed by NVIDIA Corporation under the NVIDIA
  Open Model License,
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/.
- Teacher replies (DeepSeek-V4.1-Flash, MIT weights) through the Mistral and Nebius APIs; rows
  with source_api nebius must not be made public (see README.md).
"""
_S1_NOTICE = """
# SFT Stage 1 {v} extra sources

- GitHub Advisory Database: CC-BY-4.0, https://creativecommons.org/licenses/by/4.0/. Copyright
  GitHub, Inc.
- CIRCL vulnerability-attack-techniques: CC-BY-4.0; CTID mappings Apache-2.0.
- nvidia/Nemotron-Cascade-2-SFT-Data general replay rows: Licensed by NVIDIA Corporation under the
  NVIDIA Open Model License,
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/.
- t20 sources: CyNER (MIT), AZERG (Apache-2.0); AnnoCTR rows (CC-BY-SA-4.0) are only in the
  annoctr_cc_by_sa folder.
- Gemma 4 (google/gemma-4-26B-A4B-it) outputs: Apache-2.0.
"""
_S2_T20 = """- t20 sources: CyNER (MIT) and AZERG (Apache-2.0) in the main config. AnnoCTR text
  (CC-BY-SA-4.0, Lange et al., Bosch Center for AI, including the AZERG annoctrplus split built
  on it) is only in the annoctr_cc_by_sa folder, which carries its own LICENSE.md.
- Gemma 4 (google/gemma-4-26B-A4B-it) outputs: Apache-2.0.
"""
for _v in ("v3a", "v3"):
    EXTRA_NOTICES[f"sft_stage2/{_v}"] = _S2_NOTICE.format(v=_v) + ("" if _v == "v3a" else _S2_T20)
    EXTRA_NOTICES[f"sft_stage1/{_v}"] = _S1_NOTICE.format(v=_v)

_S2_V4_NOTICE = """
# SFT Stage 2 v4 general prompts and teacher replies

- nvidia/Nemotron-Cascade-2-SFT-Data prompts: Licensed by NVIDIA Corporation under the NVIDIA
  Open Model License,
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/.
- Teacher replies through the Mistral and Baseten APIs (models, rounds and counts: `swap_report.json`
  and the `source_api` column). The v3c rows that came through the Nebius API are replaced or dropped.
"""
EXTRA_NOTICES["sft_stage2/v3c"] = _S2_NOTICE.format(v="v3c") + _S2_T20
EXTRA_NOTICES["sft_stage2/v4"] = _S2_V4_NOTICE + _S2_T20
EXTRA_NOTICES["rlvr/v3"] = EXTRA_NOTICES["rlvr/v2"].replace("RLVR v2", "RLVR v3")
EXTRA_NOTICES["rlvr/v5"] = EXTRA_NOTICES["rlvr/v2"].replace("RLVR v2", "RLVR v5")
for _g in ("midtrain/v2/g30_postcut", "midtrain/knowledge_v1/mix_postcut"):
    EXTRA_NOTICES[_g] = EXTRA_NOTICES["midtrain/v2"]
for _g in ("sft_stage1/v3/main_split", "sft_stage1/v3/annoctr_cc_by_sa_off"):
    EXTRA_NOTICES[_g] = _S1_NOTICE.format(v="v3").replace(
        "only in the\n  annoctr_cc_by_sa folder.", "only in the\n  annoctr_cc_by_sa and annoctr_cc_by_sa_off folders.")


_S2_V5_NOTICE = """
# SFT Stage 2 {v} sources

- nvidia/Nemotron-Cascade-2-SFT-Data general prompts: Licensed by NVIDIA Corporation under the
  NVIDIA Open Model License,
  https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/.
- nvidia/Nemotron-Cascade-RL-Math math prompts and gold answers: CC-BY-4.0,
  https://creativecommons.org/licenses/by/4.0/. Copyright NVIDIA Corporation.
- MITRE ATT&CK Mobile and ICS 17.1, used the same way as Enterprise ATT&CK (MITRE Terms of Use).
- CISA ICS advisories (CSAF files): US government works.
- MISP galaxy (MISP/misp-galaxy, threat-actor, tool, rat and botnet clusters written by the MISP
  Project): CC0-1.0 or BSD-2-Clause, the repository licence. No CC-BY-SA cluster is used.
- Teacher replies (DeepSeek-V4.1-Flash, MIT weights) through the Mistral and Baseten APIs.
- t20 sources in these rows: CyNER (MIT) and AZERG (Apache-2.0). AnnoCTR text (CC-BY-SA-4.0, Lange
  et al., Bosch Center for AI) is only in `sft_stage2/v5/cc_by_sa/`, which has its own LICENSE.md.
- Gemma 4 (google/gemma-4-26B-A4B-it) outputs: Apache-2.0.
"""
for _v in ("v5", "v5nsm"):
    EXTRA_NOTICES[f"sft_stage2/{_v}"] = _S2_V5_NOTICE.format(v=_v)


def v5_facts(s: Spec, c: dict) -> str:
    asm = json.loads(s.report.read_text(encoding="utf-8"))
    m = asm["main"]
    if sum(m["families"].values()) != c["rows"]:
        raise SystemExit(f"{s.config}: assembly families do not add up to {c['rows']} rows")
    _same(c["stats"]["task"], {t: v["rows"] for t, v in m["tasks"].items()}, f"{s.config} rows by task")
    return (
        f"Assembly: plain concatenation with no token cap. Rows by input family: {_counts(m['families'])}. Rows over "
        f"{_n(asm['max_tokens_kept'])} tokens are dropped ({_counts(m['dropped'])}). Main and CC-BY-SA files together: "
        f"{_n(asm['total_rows'])} rows, {_n(asm['total_tokens'])} tokens (content and reasoning), general share "
        f"{asm['general_token_share']:.1%}. An item can have more than one trace, so "
        f"{_n(c['rows_sharing_an_earlier_id'])} rows share their `id` with an earlier row.\n\n"
        "The assembly kept only `id`, `task`, `source`, `sample_idx` and `messages`: `reasoning_effort`, `source_api` "
        "and `hinted` are null on every row, including the v4 rows that have `source_api` in `sft_stage2_v4`. "
        "Teacher rows are named by `source`: `teacher_v5_fast` and `teacher_bt1*` came through Baseten, `teacher1` "
        "and `teacher_v5_mistral` through Mistral, and `teacher_v5_fast_rewrite` are thinking-off teacher rewrites of "
        "a catalog draft (short reasoning). `template_*` rows are built from gold labels with no model. The other "
        "`source` values are Gemma 4 sampling runs and general rows. No row came through the Nebius API (v4 replaced "
        "or dropped those rows).\n\n"
        "Limits: the assembly script (`outputs/coordinator/v5_assemble/assemble.py`) is not in git and "
        "`assembly_report.json` records no git commit or seed. The reports of the new rows record their commits, "
        "checks and licences (`teacher_rows_report.json`, `template_rows_report.json`). The stage overlap gate of "
        "v3 was not run on v5: some new t14 item ids are also in SFT Stage 1, which was accepted because only "
        "Stage 2 is retrained."
    )


def v5_cc_facts(s: Spec, c: dict) -> str:
    node = json.loads(s.report.read_text(encoding="utf-8"))["cc"]
    fam = node["families"]
    if sum(fam.values()) != c["rows"]:
        raise SystemExit(f"{s.config}: assembly families do not add up to {c['rows']} rows")
    return (
        f"`{s.config}` (`{s.folder}/`): {_n(fam['annoctr_v5'])} template rows built from the AnnoCTR train split gold "
        f"(template reasoning, no model) and {_n(fam['v3c_azerg'])} Gemma 4 traces on AZERG AnnoCTRPlus items taken "
        f"from `sft_stage2_v3c_annoctr_cc_by_sa` (its {_n(node['dropped']['v3c_azerg:filter'])} other AnnoCTR rows are "
        "left out). `reasoning_effort`, `source_api` and `hinted` are null on every row. See the folder LICENSE.md."
    )


def v5nsm_facts(s: Spec, c: dict) -> str:
    m = json.loads(s.report.read_text(encoding="utf-8"))["main"]
    if sum(m["families"].values()) - sum(V5NSM_DROPPED.values()) != c["rows"]:
        raise SystemExit(f"{s.config}: {c['rows']} rows is not the v5 main file minus the dropped rows")
    return (
        f"Rows left out, by `source`: {_counts(V5NSM_DROPPED)}. Before conversion the file was checked to be a "
        "drop-only subset of the `sft_stage2_v5` source file with exactly these rows removed. The script that wrote "
        "it is not in git. `reasoning_effort`, `source_api` and `hinted` are null on every row; the `source` names "
        "and the limits are those of `sft_stage2/v5/README.md`."
    )


def _stat_tables(c: dict, cols: tuple[str, ...], limit: int = 15) -> str:
    out = []
    for col in cols:
        d = c["stats"].get(col) or {}
        rows = [("null" if k == "None" else f"`{k}`", _n(v)) for k, v in list(d.items())[:limit]]
        more = f" (first {limit} of {len(d)})" if len(d) > limit else ""
        out.append(f"Rows by `{col}`{more}:\n\n{_table((col, 'Rows'), rows)}")
    return "\n\n".join(out)


def postcut_facts(s: Spec, c: dict) -> str:
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["rows_kept"] != c["rows"]:
        raise SystemExit(f"{s.config}: report rows_kept {rep['rows_kept']} but {c['rows']} rows converted")
    by_src = ", ".join(f"{k} {_n(v)}" for k, v in rep["dropped_rows_by_source"].items())
    return (f"Filter: a row is dropped when any string value of the row holds one of {len(rep['ids'])} ATT&CK "
            f"technique or tactic IDs created on or after {rep['cutoff']} (list from the benchmark audit, "
            f"sha256 `{rep['ids_json_sha256']}`). {_n(rep['rows_in'])} rows in, {_n(rep['rows_dropped'])} "
            f"dropped ({by_src}), {_n(rep['rows_kept'])} kept. Every dropped row has the ID inside its messages "
            f"({_n(rep['dropped_rows_hit_outside_messages_only'])} rows hit outside the messages only). Each "
            "shard was checked to be a drop-only copy of the same-named source shard (same lines, same order) "
            f"before conversion. Filter script `scripts/scaleup_rerun_data_fixes.py` at git "
            f"`{rep['git_commit'][:7]}`, dirty: {str(rep['git_dirty']).lower()}; the dropped rows are in "
            f"`{s.folder}/dropped_rows.jsonl`.")


def split_facts(s: Spec, c: dict) -> str:
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["rows_out"] != c["rows"]:
        raise SystemExit(f"{s.config}: report rows_out {rep['rows_out']} but {c['rows']} rows converted")
    o = rep["over_limit_total"]
    return (f"Split: {_n(rep['rows_in'])} rows in, {_n(rep['rows_out'])} out. {_n(o['rows_over'])} rows were over "
            f"{_n(rep['max_tokens'])} tokens (thinking-off template with each row's `reasoning_effort`, "
            f"gemma-4-26B-A4B-it tokenizer): {_n(o['chunks'])} chunks were kept, {_n(o['rows_dropped_whole'])} rows "
            f"could not be split and are dropped, {_n(o['chunks_left_out_first_only'])} later chunks of "
            f"`{'`, `'.join(rep['first_chunk_only'])}` rows are left out (those rows keep only their first chunk, "
            "since later chat turns refer to replies the chunk cannot see). Reply tokens kept "
            f"{_n(o['chunk_reply_tokens'])} of {_n(o['reply_tokens_over'])}. A later chunk is the leading system "
            "messages and the first user message followed by the next exchanges, so it has two user turns in a "
            f"row and never repeats an assistant turn. Source: `sft_stage1_v3` (sha256 `{rep['src_sha256']}`). "
            f"Script `scripts/scaleup_rerun_data_fixes.py split` at git `{rep['git_commit'][:7]}`, dirty: "
            f"{str(rep['git_dirty']).lower()}; chunk lists in `{s.folder}/split_rows.jsonl`.")


def v4_facts(s: Spec, c: dict) -> str:
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["v4"]["rows"] != c["rows"]:
        raise SystemExit(f"{s.config}: swap_report rows {rep['v4']['rows']} but {c['rows']} rows converted")
    d = rep["diff"]
    return (f"Swap: base `sft_stage2_v3c` ({_n(rep['base']['rows'])} rows, {_n(rep['base']['nebius_rows'])} of them "
            f"Nebius rows). {_n(rep['swapped'])} Nebius rows were replaced by Baseten replies to the same prompt and "
            f"{_n(rep['dropped'])} dropped ({_counts(rep['dropped_by_reason'])}). Replacement replies were checked "
            "for catalog names, post-cutoff content and held-out CVEs (the v3c rule) before they were taken. "
            f"Byte diff against v3c: {_counts(dict(d))}. Models by row source: "
            f"{', '.join(f'{k} as {v}' for k, v in rep['sources'].items())}. Report: "
            f"`{s.folder.rsplit('/', 1)[0]}/swap_report.json`.")


def rl_v3_facts(s: Spec, c: dict) -> str:
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["train"]["rows"] != c["rows"]:
        raise SystemExit(f"{s.config}: select_report rows {rep['train']['rows']} but {c['rows']} rows converted")
    return (f"Selection: {_n(c['rows'])} rows by task {_counts(rep['train']['by_task'])}; by source "
            f"{_counts(rep['train']['by_source'])}. Seed {rep['seed']}, git `{rep['git_commit'][:7]}`, dirty: "
            f"{str(rep['git_dirty']).lower()}. Rule: {rep['rules']['spread']}. Counts of every step, the "
            f"prescreen inputs and the overlap check: `{s.group}/select_report.json`.")


_COLUMNS = {
    "midtrain": ("`id`, `messages` (list of `{role, content, reasoning}`; `reasoning` is null), `reasoning_effort`, "
                 "`source`, `source_id`, `form`, `title`, `phrasing`, `domain`, `license`. Same schema as "
                 "`midtrain_v2_g30`."),
    "sft": ("`id`, `task`, `source`, `sample_idx`, `messages` (list of `{role, content, reasoning}`), "
            "`reasoning_effort`, `source_api`, `hinted`. Absent values are null. Same schema as the other SFT "
            "configs."),
    "rlvr": ("`id`, `task`, `bucket`, `source`, `prompt` (list of `{role, content, reasoning}`), `answer`, "
             "`reward_ref` (a JSON string), `base_n_pass`, `base_n`. Same schema as `rlvr_v2`."),
}


def derived_card(items: list[tuple[Spec, dict]]) -> str:
    """Folder card of a config derived from an earlier one (one config per folder): what it is, the build
    facts read from its report, the row counts, the files and the licences."""
    s0 = items[0][0]
    conf = [(f"`{s.config}`", f"`{s.folder}/`", _n(c["rows"]), len(c["shards"]), s.licence) for s, c in items]
    facts = "\n\n".join(s.facts(s, c) for s, c in items if s.facts)
    cols = tuple(dict.fromkeys(col for s, _ in items for col in s.stat_cols))
    stats = "\n\n".join((f"### `{s.config}`\n\n" if len(items) > 1 else "") + _stat_tables(c, s.stat_cols, s.stat_limit)
                        for s, c in items)
    convs = "\n".join(f"- `{s.folder}/conversion.json`: source JSONL sha256, schema and the read-back check."
                      for s, _ in items)
    extras = "\n".join(f"- `{h}`" for s, _ in items for _, h in s.extras)
    lic = "".join(f"\n- `{s.folder}/LICENSE.md`: CC-BY-SA-4.0." for s, _ in items if s.licence == "cc-by-sa-4.0")
    return f"""# {s0.title}

{s0.blurb}

{_table(("Config", "Folder", "Rows", "Parquet files", "Licence"), conf)}

Load with `datasets.load_dataset("{s0.repo}", "{s0.config}", split="train")`. Private; for the CyberCTI
project only.

{nebius_text(items)}{facts}

## Columns

{_COLUMNS[s0.kind]}

## Counts

The counts below are taken from the converted data. The Parquet rows were read back and compared with the
source JSONL row by row (same ids in the same order, same values; an absent optional key is null).

{stats if cols else ""}

## Files

{chr(10).join(_files(s, c) for s, c in items)}
{convs}
{extras}{lic}

## Licences

{s0.terms}
"""


def sft_stage2_v3c_card(items: list[tuple[Spec, dict]]) -> str:
    """Stage 2 v3c card: v3 minus the rows that name a held-out CVE (drop-only; report.json)."""
    main, ccs = _split_cc(items)
    (s, c), = main
    (cs, cc), = ccs
    rep = json.loads(s.report.read_text(encoding="utf-8"))
    if rep["output"]["rows"] != c["rows"] or rep["cc"]["output"]["rows"] != cc["rows"]:
        raise SystemExit("sft_stage2_v3c: report rows differ from the converted rows")
    _same(c["stats"]["task"], rep["rows_by_task_after"], f"{s.config} rows by task")
    before, after = rep["rows_by_task_before"], rep["rows_by_task_after"]
    drop = rep["dropped_by_task"]
    tasks = [(t, _n(before.get(t, 0)), _n(after.get(t, 0)), _n(drop.get(t, 0))) for t in sorted(before)]
    tt = rep["trained_tokens_after"]
    ccd = rep["cc"]["dropped"]
    conf = [(f"`{x.config}`", f"`{x.folder}/`", _n(y["rows"]), len(y["shards"]),
             "CC-BY-SA-4.0 (share-alike)" if x.licence == "cc-by-sa-4.0" else "per source, below")
            for x, y in items]
    return f"""# CyberCTI SFT Stage 2 v3c

Thinking-on SFT rows (Stage 2 of the two-stage SFT) for the CyberCTI model (Gemma 4 26B-A4B base). This is the
Stage 2 data the cluster configs `scaleup_sft_stage2_v3*_full.yaml` train on. Private; for the CyberCTI project
only. Load with `datasets.load_dataset("{SFT_REPO}", "{s.config}", split="train")`.

{_table(("Config", "Folder", "Rows", "Parquet files", "Licence"), conf)}

{nebius_text(items)}
## What changed from v3

v3c is `sft_stage2_v3` (and `sft_stage2_v3_annoctr_cc_by_sa`) with rows removed and nothing else: no row was
added or edited. Rule: {rep["rule"]}

{_n(rep["rows_in"])} rows in, {_n(rep["rows_dropped"])} dropped ({_counts(rep["dropped_by_reason"])}),
{_n(rep["rows_out"])} kept in the main config. In the AnnoCTR config {_n(rep["cc"]["input"]["rows"])} rows in,
{_n(len(ccd))} dropped (all `{ccd[0]["reason"] if ccd else "none"}`), {_n(rep["cc"]["output"]["rows"])} kept.
Before conversion each v3c file was checked to be a drop-only subset of the matching v3 file (same lines,
same order, sha256 of the v3 file equal to the report's input). The stage overlap gate of v3
(`sft_stage2/v3/overlap_v3.json`, zero_overlap true) names the v3 files; a subset of them has no overlap
either. Rows dropped: `{g_dropped(s)}`. Trained tokens after the drop: {_n(tt["total"])} ({_n(tt["cti"])} CTI,
general share {tt["general_share"]:.1%}).

{_table(("Task", "v3 rows", "v3c rows", "Dropped"), tasks)}

Rows by `source_api`, counted from the data: {api_counts(c)} (null: Gemma 4 traces and general rows).

## Columns

{_COLUMNS["sft"]}

## Files

{_files(s, c)}
- `{s.folder}/conversion.json`: source JSONL sha256, schema and the read-back check.
- `sft_stage2/v3c/report.json` (counts of every step), `sft_stage2/v3c/dropped.jsonl` (the dropped rows with
  their reason), `sft_stage2/v3c/source_jsonl_SHA256SUMS`.

AnnoCTR config (CC-BY-SA-4.0):

{_files(cs, cc)}
- `{cs.folder}/LICENSE.md`: CC-BY-SA-4.0; `{cs.folder}/conversion.json`;
  `{cs.folder}/source_jsonl_SHA256SUMS`. Its rows are Gemma 4 traces on t20 NER items whose text comes from
  AnnoCTR (CC-BY-SA-4.0, Lange et al., Bosch Center for AI). It is a separate config so that its share-alike
  terms do not reach the other rows.

## Licences

{V3C_TERMS} The AnnoCTR config holds AnnoCTR-derived rows under CC-BY-SA-4.0.
"""


def g_dropped(s: Spec) -> str:
    return next(h for _, h in s.extras if h.endswith("dropped.jsonl"))


CARDS = {"midtrain/v2": midtrain_card, "rlvr/v2": rlvr_card,
         "sft_stage2/v3a": sft_stage2_card, "sft_stage1/v3a": sft_stage1_card,
         "sft_stage2/v3": sft_stage2_card, "sft_stage1/v3": sft_stage1_card,
         "sft_stage2/v3c": sft_stage2_v3c_card, "sft_stage2/v4": derived_card, "rlvr/v3": derived_card,
         "sft_stage2/v5": derived_card, "sft_stage2/v5nsm": derived_card, "rlvr/v5": derived_card,
         **dict.fromkeys(("midtrain/v2/g30_postcut", "midtrain/knowledge_v1/mix_postcut",
                          "sft_stage1/v3/main_split", "sft_stage1/v3/annoctr_cc_by_sa_off"), derived_card)}


def root_section(items: list[tuple[Spec, dict]], today: str) -> str:
    rows = [(f"`{s.config}`", f"`{s.folder}/`", _n(c["rows"]), len(c["shards"]), f"`{s.group}/README.md`")
            for s, c in items]
    repo = items[0][0].repo
    calls = "\n".join(f'load_dataset("{repo}", "{s.config}", split="train")' for s, _ in items)
    sa = [s.config for s, _ in items if s.licence == "cc-by-sa-4.0"]
    blurbs = "".join(f"`{s.config}`: {s.blurb}\n\n" for s, _ in items if s.blurb)
    extra = nebius_text(items)
    if len(sa) == 1:
        extra += f"\n`{sa[0]}` is licensed CC-BY-SA-4.0 (share-alike); keep it apart from the other configs.\n"
    elif sa:
        extra += (f"\n`{'`, `'.join(sa)}` are licensed CC-BY-SA-4.0 (share-alike); keep them apart from "
                  "the other configs.\n")
    new = sorted({(_version(s), s.previous[0]) for s, _ in items if s.previous})
    head, note = "Parquet configs", ""
    if new:
        head = f"SFT {', '.join(v for v, _ in new)} Parquet configs"
        note = "".join(
            f"SFT {v} is the version used for training. It differs from {pv} (the `*_{pv}` configs, "
            f"kept for reference) by the extra t20 sampling rounds r6 (8 samples per permissive t20 "
            f"item) and r6cc (4 samples per AnnoCTR item, in the CC-BY-SA config "
            f"`sft_stage2_{v}_annoctr_cc_by_sa`) and the Stage 2 cap fix (t01 to t03 keep the 0.25 "
            f"answer cap); Stage 1 {v} loses the items that moved to Stage 2.\n\n"
            for v, pv in new)
    return f"""## {head} (scale-up v2, added {today})

{note}Each config below is a folder of zstd Parquet shards with one schema. The folder README
describes the rows, checks and licences. Folders added earlier hold plain JSONL files and are
not configs; load those with `data_files=`.

{_table(("Config", "Folder", "Rows", "Parquet files", "Card"), rows)}

{blurbs}{extra}
```python
from datasets import load_dataset
{calls}
```
"""


def write_once(path: Path, text: str, rewrite: bool) -> None:
    if path.exists() and path.read_text(encoding="utf-8") != text and not rewrite:
        raise SystemExit(f"{path} exists with other content; pass --rewrite-cards to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------- hub


def hub_tree(api, repo: str, rev: str) -> dict[str, tuple[str, str | None]]:
    out = {}
    for f in api.list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True):
        if hasattr(f, "blob_id"):
            out[f.path] = (f.blob_id, f.lfs.sha256 if getattr(f, "lfs", None) else None)
    return out


def hub_sha256(repo: str, rev: str, path: str) -> str:
    """Stream a file from the Hub at a revision and hash it (nothing written to disk)."""
    import hashlib

    from huggingface_hub import HfFileSystem

    h = hashlib.sha256()
    with HfFileSystem().open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20) as fh:
        for chunk in iter(lambda: fh.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_check(path_or_repo: str, config: str, rows: int | None, first_id: str,
               revision: str | None = None, data_files: list[str] | None = None) -> dict:
    """Load a config with datasets (streaming); count rows when rows is given. With data_files,
    load those staged Parquet shards directly (the staged root README also lists configs from
    earlier pushes whose shards are not in the staging folder)."""
    from datasets import load_dataset

    if data_files:
        ds = load_dataset("parquet", data_files=data_files, split="train", streaming=True)
    else:
        ds = load_dataset(path_or_repo, config, split="train", streaming=True, revision=revision)
    it = iter(ds)
    first = next(it)
    if first["id"] != first_id:
        raise SystemExit(f"{config}: first row {first['id']} != {first_id}")
    if rows is None:
        return {"config": config, "first_id_ok": True}
    n = 1 + sum(1 for _ in it)
    if n != rows:
        raise SystemExit(f"{config}: load_dataset gives {n} rows, expected {rows}")
    return {"config": config, "rows": n, "first_id_ok": True}


def first_id(spec: Spec) -> str:
    return next(iter_rows(spec.sources))[1]["id"]


# ---------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", action="append", required=True, help="config name (repeatable)")
    ap.add_argument("--staging", type=Path, default=OUT / "hub_staging")
    ap.add_argument("--target-mb", type=int, default=200)
    ap.add_argument("--rewrite-cards", action="store_true", help="replace staged cards and README")
    ap.add_argument("--skip-local-load", action="store_true")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/datasets.yaml")
    ap.add_argument("--push", action="store_true", help="upload (needs user approval)")
    args = ap.parse_args(argv)

    allspecs = specs()
    unknown = [c for c in args.config if c not in allspecs]
    if unknown:
        raise SystemExit(f"unknown configs {unknown}; known: {sorted(allspecs)}")
    chosen = [allspecs[c] for c in args.config]
    # Only configs marked optional (data still being built) may be skipped; all others fail loudly below.
    skipped = [s for s in chosen if s.optional and not all(p.exists() for p in s.sources)]
    for s in skipped:
        print(f"skipped {s.config}: source not there yet: {', '.join(str(p) for p in s.sources)}", flush=True)
    chosen = [s for s in chosen if s not in skipped]
    if not chosen:
        print("nothing to stage: every named config is still missing its source (no Hub call made)")
        return
    repos = {s.repo for s in chosen}
    if len(repos) != 1:
        raise SystemExit("one repo per run (one commit per repo)")
    repo = repos.pop()
    if repo not in ALLOWED_REPOS:
        raise SystemExit(f"{repo} is not an allowed repo")
    problems = []
    for s in chosen:
        for p in [*s.sources, *(x for x, _ in s.extras)]:
            if forbidden(p) or forbidden(Path(p).resolve()):
                problems.append(f"{s.config}: {p} must not be published")
        if not s.sources:
            problems.append(f"{s.config}: no source files")
        problems += s.check(s)
    if problems:
        raise SystemExit("problems: " + json.dumps(problems, indent=1))
    commit, dirty = git_info()
    schemas = _schemas()
    repo_dir = args.staging / repo.split("/", 1)[1]
    items = []
    for s in chosen:
        conv = stage_config(s, schemas[s.kind], repo_dir, args.target_mb << 20, commit, dirty)
        if s.rows is not None and conv["rows"] != s.rows:
            raise SystemExit(f"{s.config}: {conv['rows']} rows converted, the build report promises {s.rows}")
        items.append((s, conv))
        print(json.dumps({"config": s.config, "rows": conv["rows"], "shards": conv["shards"],
                          "verify": conv["verify"]}, indent=1), flush=True)

    # Cards, notices, extras.
    uploads: list[tuple[Path, str]] = []
    groups: dict[str, list] = collections.defaultdict(list)
    for s, c in items:
        groups[s.group].append((s, c))
        uploads += [(repo_dir / s.folder / x["file"], f"{s.folder}/{x['file']}") for x in c["shards"]]
        uploads.append((repo_dir / s.folder / "conversion.json", f"{s.folder}/conversion.json"))
        uploads += s.extras
    for g, its in groups.items():
        card = repo_dir / g / "README.md"
        write_once(card, CARDS[g](its), args.rewrite_cards)
        notice = repo_dir / g / "NOTICE.md"
        write_once(notice, NOTICES.read_text(encoding="utf-8").rstrip("\n") + "\n" + EXTRA_NOTICES[g],
                   args.rewrite_cards)
        uploads += [(card, f"{g}/README.md"), (notice, f"{g}/NOTICE.md")]
        for s, _ in its:
            if s.licence == "cc-by-sa-4.0":
                lic = repo_dir / s.folder / "LICENSE.md"
                write_once(lic, cc_by_sa_text(s), args.rewrite_cards)
                uploads.append((lic, f"{s.folder}/LICENSE.md"))

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    ri = api.repo_info(repo, repo_type="dataset")
    if not ri.private:
        raise SystemExit(f"{repo} is not private; refusing")
    base = ri.sha
    before = hub_tree(api, repo, base)
    old_readme = Path(hf_hub_download(repo, "README.md", repo_type="dataset", revision=base,
                                      local_dir=repo_dir / f".hub_readme_{base[:12]}")).read_text(encoding="utf-8")
    today = date.today().isoformat()
    readme = add_configs(old_readme, [(s.config, s.folder) for s, _ in items], root_section(items, today))
    readme_path = repo_dir / "README.md"
    write_once(readme_path, readme, args.rewrite_cards)
    uploads.append((readme_path, "README.md"))

    for local, hub in uploads:
        if forbidden(local) or forbidden(Path(local).resolve()) or forbidden(hub):
            raise SystemExit(f"refusing to upload {local} as {hub}")
    hubs = [h for _, h in uploads]
    if len(set(hubs)) != len(hubs):
        raise SystemExit("two uploads share a Hub path")
    clash = [h for h in hubs if h != "README.md" and h in before]
    if clash:
        raise SystemExit(f"paths already on the Hub (no overwrites): {clash}")

    if not args.skip_local_load:
        for s, c in items:
            shards = [str(repo_dir / s.folder / x["file"]) for x in c["shards"]]
            print(json.dumps(load_check(str(repo_dir), s.config, c["rows"], first_id(s),
                                        data_files=shards)), flush=True)

    plan = [{"local": str(p), "hub": h, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p, h in uploads]
    print(json.dumps({"repo": repo, "private": ri.private, "base_revision": base, "push": args.push,
                      "git_commit": commit, "git_dirty": dirty,
                      "upload_mb": round(sum(f["bytes"] for f in plan) / 2**20, 1),
                      "files": plan}, indent=1), flush=True)
    summary = {
        "repo": repo, "base_revision": base,
        "configs": {s.config: {"rows": c["rows"], "parquet_files": len(c["shards"]),
                               "parquet_mb": round(sum(x["bytes"] for x in c["shards"]) / 2**20, 1),
                               "jsonl_mb": round(c["jsonl_bytes"] / 2**20, 1)} for s, c in items},
        "skipped_missing_source": [s.config for s in skipped],
        "push_command": ("python scripts/scaleup_push_hub.py "
                         + " ".join(f"--config {s.config}" for s, _ in items) + f" --staging {args.staging} --push"),
    }
    print(json.dumps(summary, indent=1), flush=True)
    if not args.push:
        print("dry run: nothing uploaded")
        return
    if dirty:
        raise SystemExit("refusing to push from a dirty tree: commit first")

    from huggingface_hub import CommitOperationAdd

    info = api.whoami()
    org = repo.split("/", 1)[0]
    if org not in {info.get("name")} | {o.get("name") for o in info.get("orgs") or []}:
        raise SystemExit(f"the Hugging Face token does not belong to {org!r}")
    names = ", ".join(s.config for s, _ in items)
    res = api.create_commit(
        repo, repo_type="dataset", parent_commit=base,
        operations=[CommitOperationAdd(path_in_repo=h, path_or_fileobj=str(p)) for p, h in uploads],
        commit_message=f"Scale-up v2 Parquet configs: {names} (git {commit[:7]})",
    )
    rev = res.oid
    print(json.dumps({"pushed": repo, "revision": rev}), flush=True)
    for f in plan:
        got = hub_sha256(repo, rev, f["hub"])
        if got != f["sha256"]:
            raise SystemExit(f"download check failed for {f['hub']} at {rev}")
    after = hub_tree(api, repo, rev)
    changed = [p for p, b in before.items() if p != "README.md" and after.get(p) != b]
    if changed:
        raise SystemExit(f"earlier files changed on the Hub: {changed}")
    from datasets import get_dataset_config_names

    names_on_hub = get_dataset_config_names(repo, revision=rev)
    missing = [s.config for s, _ in items if s.config not in names_on_hub]
    if missing:
        raise SystemExit(f"configs not seen on the Hub: {missing}")
    # Count every row through the Hub README configs (the local check cannot run when the README
    # also lists configs from an earlier push that are not in this staging folder).
    loads = [load_check(repo, s.config, c["rows"], first_id(s), revision=rev) for s, c in items]

    sha_of = {f["hub"]: f["sha256"] for f in plan}
    entries = []
    for s, c in items:
        rep = json.loads(s.report.read_text(encoding="utf-8")) if s.report else {}
        src = ", ".join(f"{Path(x['file']).name} {x['sha256'][:12]}" for x in c["sources"])
        for x in c["shards"]:
            hub = f"{s.folder}/{x['file']}"
            entries.append({
                "name": f"scaleup_{s.config}_{Path(x['file']).stem}".replace("-", "_"),
                "hf_repo": repo, "hf_revision": rev, "hf_path": hub,
                "git_commit": rep.get("git_commit", c["git_commit"]),
                "git_dirty": rep.get("git_dirty", c["git_dirty"]),
                "seed": rep.get("seed", 42), "rows": x["rows"], "created": today,
                "sha256": sha_of[hub],
                "local_path": str(repo_dir / s.folder / x["file"]),
                "train_ok": True,
                "notes": (f"Config {s.config} (private). Parquet shard converted by "
                          f"scripts/scaleup_push_hub.py at git {c['git_commit'][:7]} from {src}; "
                          f"sha256 is of the Parquet shard; read-back check in "
                          f"{s.folder}/conversion.json." + (f" {s.note}" if s.note else "")),
            })
    text = args.manifest.read_text(encoding="utf-8")
    known = {e.get("name") for e in yaml.safe_load(text)["datasets"]}
    dup = [e["name"] for e in entries if e["name"] in known]
    if dup:
        raise SystemExit(f"manifest names already used: {dup}")
    if not text.endswith("\n"):
        text += "\n"
    args.manifest.write_text(text + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True),
                             encoding="utf-8")
    yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    record = {"repo": repo, "base_revision": base, "revision": rev, "files": plan,
              "sha256_check": "all files streamed back and matched", "earlier_files_unchanged": True,
              "configs_on_hub": names_on_hub, "load_checks": loads}
    (repo_dir / f"push_{rev[:12]}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("repo", "revision", "configs_on_hub", "load_checks")}))
    print(f"pushed {repo}@{rev}; all {len(plan)} files streamed back and matched; "
          f"{len(entries)} entries appended to {args.manifest}")


if __name__ == "__main__":
    main()
