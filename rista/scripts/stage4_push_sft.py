"""Push the frozen Stage 4 SFT mix and the Stage 5 RL candidates to a private Hub dataset.

Several SFT versions go in one commit (--sft v1=DIR --sft v1-large=DIR). Dry run by default:
checks the files against their reports and configs, writes one dataset card for all versions
(--card-out) and prints the upload plan. With --push (user approval
needed) it checks that the token belongs to the org and that the repo is private (creating it
private if absent), uploads in one commit, downloads every file back at the new revision to
compare sha256, and appends the entries to data/manifests/datasets.yaml.

Hub layout: README.md, sft/<version>/{train.jsonl, assembly_report.json, overlap_id_check.json},
rl/<version>/rl_candidates.jsonl, rl/<version>/rl_report.json. Files that quote test or
benchmark text (decontam_hits.jsonl, decontam_prompt_included_top.jsonl) stay local.

Usage: python scripts/stage4_push_sft.py --sft v1=outputs/stage4/sft_final/v1 \
    --sft v1-large=outputs/stage4/sft_final/v1-large --rl-dir outputs/stage4/rl/v2 [--push]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.provenance import git_info, sha256_file

REPO = "RISys-Lab/CyberCTI-SFT"
ROOT = Path(__file__).resolve().parents[1]


def rule_text(cfg: dict) -> str:
    many, few = int(cfg.get("traces_many", 1)), int(cfg.get("traces_few", 2))
    if "many_pass_rate" in cfg:
        return (
            f"Items where at least {float(cfg['many_pass_rate']):.0%} of Gemma's replies to the "
            f"original prompt pass (after the catalog filter) give up to {many} trace(s), other "
            f"solved items up to {few} (distinct replies; replies to the original prompt first)."
        )
    lo = int(cfg["many_pass_min"])
    return (
        f"Items solved {lo} to 8 times give up to {many} trace(s), items solved 1 to {lo - 1} "
        f"times up to {few} (distinct replies)."
    )


def runs_text(build: dict | None) -> str:
    """The sampling runs behind a multi-run build (v2 and later)."""
    if not build or "runs" not in build or len(build["runs"]) < 2:
        return ""
    parts = []
    for name, r in build["runs"].items():
        spec = r["spec"]
        kind = (
            "teacher model replies"
            if spec.get("teacher")
            else "Gemma replies to the prompt with the mitigation reference block"
            if spec.get("prompt_variant")
            else "Gemma replies"
        )
        n = f", {spec['n_samples']} per item" if spec.get("require_complete", True) else ""
        parts.append(f"{name} ({r['items_used']} items, {kind}{n})")
    rows = collections.Counter()
    for t in (build.get("tasks") or {}).values():
        rows.update(t.get("traces_final_by_run") or {})
    hits = sum(sum(v.values()) for v in (build.get("block_reference_hits") or {}).values())
    variant = any(r["spec"].get("prompt_variant") for r in build["runs"].values())
    text = (
        "CTI traces come from the sampling runs " + ", ".join(parts) + "; traces chosen per run: "
        + ", ".join(f"{k} {v}" for k, v in sorted(rows.items())) + ". "
    )
    if variant:
        text += (
            "The t14 reference block lists every active ATT&CK Enterprise mitigation created "
            "before the cutoff (ID and name), the same for every item, so it carries no answer. "
            "SFT rows from that run carry the original prompt without the block, and any reply "
            "whose reasoning or answer refers to the block (patterns in build_report.json, "
            f"{hits} pattern hits) was dropped, never edited. "
        )
    return text


def cve_text(rep: dict) -> str:
    n = sum((rep.get("test_cve_in_prompt_removed") or {}).values())
    return (
        f"{n} rows whose prompt names a CVE that a test or benchmark file also names were "
        "removed. "
    )


def catalog_text(cfg: dict) -> str:
    runs = cfg.get("runs") or []
    if runs and all(r.get("catalog_flags") for r in runs):
        return (
            "A passing reply whose reasoning or answer pairs an ATT&CK, CWE or CAPEC ID with the "
            "name of a different catalog entry (for example M1038 called Software Configuration) "
            "was never chosen, in every run. Most t14 (mitigations) replies to the original "
            "prompt fail this check, so few t14 traces come from them (rows per source are in "
            "the table below). "
        )
    if not cfg.get("catalog_flags"):
        return ""
    return (
        "A passing reply whose reasoning pairs an ATT&CK, CWE or CAPEC ID with the name of a "
        "different catalog entry (for example M1038 called Software Configuration) was never "
        "chosen; this left t14 (mitigations) with very few traces, since most of its passing "
        "replies name mitigation IDs wrongly. "
    )


def find(p: str, sha: str | None, d: Path) -> Path:
    """A path recorded in a report: as given if absolute, else relative to the current folder or
    to the repo root of the outputs folder d (the worktree that wrote it); the candidate whose
    sha256 matches the report wins, so a mixed card (v1 built in another worktree) resolves."""
    q = Path(p)
    if q.is_absolute():
        return q
    roots = [Path.cwd()]
    parts = d.resolve().parts
    if "outputs" in parts:
        roots.append(Path(*parts[: parts.index("outputs")]))
    cands = [r / q for r in roots if (r / q).exists()]
    for c in cands:
        if sha is None or sha256_file(c) == sha:
            return c
    return cands[0] if cands else q


def flag_text(v: str, cfg: dict, build: dict | None, rl_in_file: int | None = None) -> str:
    """Flagged variants: no task cap (v2-wide) and RL items with rows (v2-full)."""
    out = ""
    if float(cfg.get("task_share", 0.2)) >= 1:
        out += (
            f"**Flagged variant ({v}): no task cap and a {float(cfg['answer_share_budgeted']):.0%} "
            "gold-answer cap on every task**, so tasks and labels are less balanced than in the "
            "capped version (top answer share per task in the build report). "
        )
    if build and build.get("sft_uses_rl_items"):
        out += (
            f"**Flagged full-coverage variant ({v}): {rl_in_file if rl_in_file is not None else build.get('rl_items_with_rows', 0)} Stage 5 RL "
            "candidates have SFT rows here.** Do not use it for a model that then runs RL on "
            "those candidates; the RL list itself is unchanged. "
        )
    return out


def post_cutoff_text(build: dict | None) -> str:
    pc = (build or {}).get("post_cutoff") or {}
    if not pc.get("path"):
        return ""
    dropped = sum(sum(c.values()) for c in (pc.get("excluded_by_task_run") or {}).values())
    exempt = sum(
        n for t in (pc.get("passing_replies_hit") or {}).values() for c in t.values()
        for k, n in c.items() if k.startswith("exempt_")
    )
    return (
        "Post-cutoff labels: a reply was never chosen when its item's gold uses ATT&CK facts "
        "from after the 2025-07-01 cutoff (a technique created after it, or, on t14, a "
        "mitigation linked to the technique only by a relation created after it, such as M1037 "
        f"on T1105); {dropped} passing replies were dropped this way. Items whose post-cutoff "
        f"technique ID is stated in their own prompt are exempt ({exempt} passing replies kept), "
        "since copying a given ID is not recall. "
    )


def source_rows(tok: dict) -> str:
    """Rows per task and source group of a token-capped version (Gemma, catalog run, teacher)."""
    src = tok.get("rows_by_task_source") or {}
    if not src:
        return ""
    lines = ["| Task | Gemma | Gemma with the t14 block | Teacher |", "|---|---|---|---|"]
    for t, c in src.items():
        if t.startswith("general"):
            continue
        g = collections.Counter()
        for s, n in c.items():
            g["teacher" if s.startswith("teacher") else "cat" if s.startswith("t14cat") else "gemma"] += n
        lines.append(f"| {t} | {g['gemma']} | {g['cat']} | {g['teacher']} |")
    return "\n\nCTI rows per source:\n\n" + "\n".join(lines)


def overlap_text(sft_dir: Path, pi: dict) -> str:
    chk_path = sft_dir / "overlap_id_check.json"
    base = (
        f"With prompts included, {pi.get('rows_with_hits', 'n/a')} rows share at least one "
        "13-gram with a test or benchmark file (report only; Stage 3 counted this text as "
        "templates on its full train files)."
    )
    if not chk_path.exists():
        return base + " The strongest overlaps were not checked by record ID."
    c = json.loads(chk_path.read_text(encoding="utf-8"))
    shared = c.get("shared") or []
    tail = (
        "none shares a record ID with the matched file."
        if not shared
        else f"{len(shared)} share(s) a CVE ID with a matched file; listed in "
        "overlap_id_check.json and read by hand."
    )
    return (
        base
        + f" The {c['checked']} rows with the most shared 13-grams were compared by "
        f"CVE or GHSA ID with the matched files: {c.get('different_record_ids', 0)} have "
        f"different IDs, {c.get('no_record_id_in_prompt', 0)} have no record ID (detection "
        f"rules), {c.get('not_in_output', 0)} were removed anyway; {tail}"
    )


def version_section(
    v: str, sft_dir: Path, rep: dict, cfg: dict, build: dict | None = None, tok: dict | None = None,
    api: dict | None = None, rl_in_file: int | None = None, n_hinted: int = 0,
) -> str:
    c, dc = rep["counts"], rep["decontam"]
    pi = rep.get("decontam_prompt_included_report_only", {})
    ts = rep.get("task_share", {})
    if tok:  # token-capped variant of an assembled version
        by_task_rows = tok["rows_by_task"]
        n_gen = sum(n for t, n in by_task_rows.items() if t.startswith("general"))
        n_rows, sha = tok["output"]["rows"], tok["output"]["sha256"]
        tt = tok["trained_tokens"]
        head = (
            f"`sft/{v}/train.jsonl`: {n_rows} rows ({n_rows - n_gen} CTI traces, {n_gen} general "
            f"rows), sha256 `{sha}`. Token-capped from the assembled `{tok['input']['path']}` "
            f"(sha256 `{tok['input']['sha256']}`) by `scripts/stage4_token_cap.py`: every CTI row, "
            f"all general chat and stem rows, then general math rows in seeded hash order while "
            f"general rows stay at or below {tok['share']:.0%} of trained tokens (assistant reply "
            f"plus reasoning, Gemma tokenizer): {tt['total']:,} trained tokens, {tt['cti']:,} CTI, "
            f"general share {tt['general_share']:.1%}. Counts: `sft/{v}/token_cap_report.json` and "
            f"`sft/{v}/assembly_report.json` (the assembly it was cut from)."
        )
        if n_hinted:
            head += (
                f" {n_hinted} CTI rows are hinted (field `hinted: true`): the teacher first answered with "
                "the gold answer shown as a suggestion that might be wrong, and the row holds a rewrite of "
                "that reply that mentions neither the suggestion nor the draft. Hinted rows fill only "
                "items that no unhinted reply solved cleanly."
            )
        by_task = "\n".join(
            f"| {t} | {n} | {tok['trained_tokens_by_task'].get(t, 0):,} |" for t, n in by_task_rows.items()
        )
        table = "| Task | Rows | Trained tokens |\n|---|---|---|\n" + by_task + source_rows(tok)
    else:
        by_src = ", ".join(f"{s} {n}" for s, n in c["by_source"].items())
        head = (
            f"`sft/{v}/train.jsonl`: {c['rows']} rows ({c['cti']} CTI traces, {c['hints']} hinted CTI\n"
            f"traces, {c['general']} general rows), sha256 `{rep['output']['sha256']}`. Sources: {by_src}.\n"
            f"Counts of every step: `sft/{v}/assembly_report.json`."
        )
        table = "| Task | Rows |\n|---|---|\n" + "\n".join(f"| {t} | {n} |" for t, n in c["by_task"].items())
    task_cap = (
        " (there is no task cap)"
        if float(cfg["task_share"]) >= 1
        else f" and the {cfg['task_share']:.0%} task cap, re-applied at the final size, removed "
        f"{sum((ts.get('trimmed') or {}).values())} more"
    )
    return f"""## SFT {v}

{flag_text(v, cfg, build, rl_in_file)}{head}
Built at git commit `{rep["git_commit"]}` (dirty: {rep["git_dirty"]}), seed {rep["seed"]},
config `{rep["config"]}`.

{runs_text(build)}{rule_text(cfg)} When the traces were selected, no gold answer held more than
{cfg["answer_share_budgeted"]:.0%} of a capped task ({cfg["answer_share_whole"]:.0%} on tasks
sampled whole) and no t06 score source more than {cfg["t06_assigner_share"]:.0%}. The overlap
check then removed {dc["rows_removed"]} rows{task_cap}, so these shares can move slightly.
{cve_text(rep)}{catalog_text(cfg)}{post_cutoff_text(build)}{overlap_text(sft_dir, pi)}

{table}{api_text(api)}
"""


def api_text(api: dict | None) -> str:
    """Teacher rows of the file by the API that produced them (row field source_api)."""
    if not api:
        return ""
    return "\n\nTeacher rows by API (`source_api`): " + ", ".join(f"{k} {n}" for k, n in sorted(api.items())) + "."


def card(sections: list[str], rl: dict, rl_v: str, full: list[str] | None = None,
         teacher: str = "") -> str:
    rl_tasks = "\n".join(
        f"| {t} | {v['source']} | {v['candidates']} |" for t, v in rl["tasks"].items()
    )
    rl_rows = (
        "No RL candidate has an SFT row in any version above"
        + (f" except the flagged full-coverage version(s) {', '.join(full)}" if full else "")
        + "."
    )
    return f"""---
license: other
pretty_name: CyberCTI SFT
private: true
---

# CyberCTI SFT

Supervised fine-tuning rows for the CyberCTI model (Gemma 4 26B-A4B base) and the candidate
prompt list for the Stage 5 RL run. Built by `scripts/stage4_build_sft.py`,
`scripts/stage4_assemble_sft.py` and `scripts/stage4_rl_prompts.py`.

## Row format

`{{"messages": [{{"role", "content", "reasoning"}}, ...], "id", "task", "source", "sample_idx"}}`.
`reasoning` is null on system and user turns and holds the model's thinking on the final
assistant turn. Teacher rows (v2 and later) add `source_api`, the API that produced the reply. Halo reads it with `conversation_field: messages` and the
`gemma4-reasoning-effort.jinja` template; rows above 16,384 tokens are dropped there.

## How the CTI rows were made

Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it`, Apache-2.0) answered frozen Stage 3 train items
8 times each in run r1 (thinking on, temperature 1.0); v2 and later versions add runs with 4
replies per item, listed in their sections. A reply is kept only if the task scorer accepts
it (exact answer; exact CVSS vector; for set tasks no wrong element and recall of at least
0.5; for t18 precision of at least 0.9), it stopped normally, and it has reasoning and an
answer. Half the sampled items of t01 to t03, t07 to t09 and t15 to t19 are held out for RL
and never get a trace. Every row was checked with word 13-grams against all benchmark files
and every CTI test file (prompts plus answers longer than a label); rows sharing any 13-gram
were removed. CTI rows are checked on what the model wrote (reasoning and reply) minus text
copied from their own prompt, because their prompts are Stage 3 train items already
deduplicated against the same files.

## How the general rows were made

Prompts from NVIDIA Nemotron sets (`nvidia/Nemotron-Post-Training-Dataset-v1` math and stem
splits, `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4` chat split, first user turn,
after personal-data and quality filters), answered by the same Gemma 4 model with thinking on;
the datasets' own replies are not used. Math replies are kept only when the final answer
matches the reference; stem replies only when the answer matches a reference (unchecked stem
rows are not used); chat replies need a normal stop, reasoning and a reply. The same 13-gram
check against every benchmark and CTI test file applies, and general rows are capped at 25% of
the rows of each assembled version; the `-tok25` versions cap them at 25% of trained tokens.

{chr(10).join(sections)}
## RL candidates

`rl/{rl_v}/rl_candidates.jsonl`: {rl["candidates"]} train items in the Stage 3 item format with
an `r1` field (passes out of 8 for Gemma 4 26B-A4B, null for items not sampled); counts and
caps in `rl/{rl_v}/rl_report.json`. {rl_rows}

| Task | Source | Candidates |
|---|---|---|
{rl_tasks}

## Licenses

Prompts come from the CyberCTI Stage 3 train split (CVE records under the CVE Terms of Use;
MITRE ATT&CK, CWE and CAPEC text under the MITRE Terms of Use, notice kept; other sources as
listed in that dataset's NOTICE.md). Replies were generated by Gemma 4 (Apache-2.0). General
rows, if any, use NVIDIA Nemotron prompts (CC-BY-4.0, or OpenMDW-1.1 for the chat set) with
Gemma replies. {teacher}Private; for the CyberCTI project only.
"""


def rel_path(p: Path, root: Path = ROOT) -> str:
    """Path relative to the repo root when it lies inside it, else as given."""
    try:
        return Path(p).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


def sft_manifest_row(v: str, d: Path, rep: dict, tok: dict | None, sha: str) -> dict:
    """Manifest row of one SFT version with its own provenance: a token-capped version takes its
    row count, git commit, dirty flag and seed from token_cap_report.json, others from
    assembly_report.json."""
    own = tok or rep
    return {
        "kind": "sft",
        "version": v,
        "hub": f"sft/{v}/train.jsonl",
        "local": d / "sft_train.jsonl",
        "sha256": sha,
        "rows": tok["output"]["rows"] if tok else rep["counts"]["rows"],
        "git_commit": own["git_commit"],
        "git_dirty": own["git_dirty"],
        "seed": own["seed"],
        "notes": f"Stage 4 SFT mix {v}; see sft/{v}/assembly_report.json",
    }


def manifest_entries(repo: str, rev: str, rows: list[dict], root: Path = ROOT) -> list[dict]:
    today = date.today().isoformat()
    return [
        {
            "name": f"stage4_{r['kind']}_{r['version']}".replace("-", "_"),
            "hf_repo": repo,
            "hf_revision": rev,
            "hf_path": r["hub"],
            "git_commit": r["git_commit"],
            "git_dirty": r["git_dirty"],
            "seed": r["seed"],
            "rows": r["rows"],
            "created": today,
            "sha256": r["sha256"],
            "local_path": rel_path(r["local"], root),
            "train_ok": True,  # SFT rows and RL candidates are all Stage 3 train items
            "notes": r["notes"],
        }
        for r in rows
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--sft",
        action="append",
        required=True,
        metavar="VERSION=DIR",
        help="assembled SFT folder per version, e.g. v1=outputs/stage4/sft_final/v1",
    )
    ap.add_argument("--rl-dir", type=Path, required=True)
    ap.add_argument("--rl-version", default="v1")
    ap.add_argument(
        "--card-out", type=Path, default=Path("outputs/stage4/sft_final/README.md")
    )
    ap.add_argument(
        "--card-sft",
        action="append",
        default=[],
        metavar="VERSION=DIR",
        help="version already on the Hub: described in the card, not uploaded",
    )
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--push", action="store_true", help="upload (needs user approval)")
    args = ap.parse_args(argv)

    rl = json.loads((args.rl_dir / "rl_report.json").read_text(encoding="utf-8"))
    rl_file = args.rl_dir / "rl_candidates.jsonl"
    rl_lines = rl_file.read_text(encoding="utf-8").splitlines()
    n_rl = len(rl_lines)
    rl_ids = {json.loads(ln)["id"] for ln in rl_lines}
    problems = []
    if n_rl != rl["candidates"] or rl["sft_overlap"]:
        problems.append("rl_candidates.jsonl does not match rl_report.json")
    if rl["git_dirty"]:
        problems.append("the RL list was built on a dirty tree")
    versions, sections = [], []
    full_versions: list[str] = []
    teacher_runs: list[tuple[str, str]] = []
    teacher_terms: set[str] = set()
    teacher_api_rows: dict[str, dict[str, int]] = {}
    upload = {s.split("=", 1)[0] for s in args.sft}
    for spec in args.card_sft + args.sft:
        v, d = spec.split("=", 1)
        d = Path(d)
        f = d / "sft_train.jsonl"
        tok = None
        if (d / "token_cap_report.json").exists() and not (d / "assembly_report.json").exists():
            # Token-capped variant: its rows come from an assembled folder.
            tok = json.loads((d / "token_cap_report.json").read_text(encoding="utf-8"))
            tin = find(tok["input"]["path"], tok["input"]["sha256"], d)
            base = tin.parent
            if sha256_file(tin) != tok["input"]["sha256"]:
                problems.append(f"{v}: the assembled file changed since the token cap")
            if sha256_file(f) != tok["output"]["sha256"]:
                problems.append(f"{v}: sft_train.jsonl does not match token_cap_report.json")
            if tok.get("git_dirty"):
                problems.append(f"{v}: token cap ran on a dirty tree")
        else:
            base = d
        rep = json.loads((base / "assembly_report.json").read_text(encoding="utf-8"))
        cfg_path = find(rep["config"], rep.get("config_sha256"), base)
        cfg, _ = s4.load_config(cfg_path)
        if tok is None and sha256_file(f) != rep["output"]["sha256"]:
            problems.append(f"{v}: sft_train.jsonl does not match assembly_report.json")
        if sha256_file(cfg_path) != rep["config_sha256"]:
            problems.append(f"{v}: config changed since the assembly")
        if rep["git_dirty"]:
            problems.append(f"{v}: built on a dirty tree")
        cti_in = rep["inputs"]["cti"]
        build_path = find(cti_in["path"], cti_in.get("sha256"), base).parent / "build_report.json"
        build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else None
        is_full = bool(build and build.get("sft_uses_rl_items"))
        if is_full:
            full_versions.append(v)
            if "full" not in v:
                problems.append(f"{v}: RL items have rows but the version name does not say full")
        for name, r in ((build or {}).get("runs") or {}).items():
            if r["spec"].get("teacher"):
                teacher_runs.append((v, name))
                if not cfg.get("teacher_terms"):
                    problems.append(f"{v}: teacher run {name} but no teacher_terms in the config")
                else:
                    teacher_terms.add(str(cfg["teacher_terms"]).strip())
        api: collections.Counter = collections.Counter()
        n_hinted = 0
        ids = set()
        for ln in f.read_text(encoding="utf-8").splitlines():  # card-only versions too
            r = json.loads(ln)
            ids.add(r["id"])
            n_hinted += r.get("hinted") is True
            if "source_api" in r:
                api[r["source_api"]] += 1
        if v in upload:
            if ids & rl_ids and not is_full:
                problems.append(f"{v}: {len(ids & rl_ids)} RL candidates have SFT rows")
            versions.append((v, d, rep, base, tok, build_path if build else None))
            if api:
                teacher_api_rows[v] = dict(sorted(api.items()))
        # RL candidates counted in the file itself (the build report counts them before assembly).
        sections.append(version_section(v, base, rep, cfg, build, tok, api, len(ids & rl_ids), n_hinted))
    commit, dirty = git_info()
    args.card_out.parent.mkdir(parents=True, exist_ok=True)
    if len(teacher_terms) > 1:
        problems.append("versions state different teacher_terms")
    teacher = (
        " ".join(sorted(teacher_terms)) + " (Teacher rows: source "
        + ", ".join(sorted({n for _, n in teacher_runs})) + "; the row field source_api names the API.) "
        if teacher_runs and teacher_terms else ""
    )
    args.card_out.write_text(
        card(sections, rl, args.rl_version, full_versions, teacher), encoding="utf-8"
    )
    files = [(args.card_out, "README.md")]
    for v, d, _, base, tok, build_path in versions:
        files += [
            (d / "sft_train.jsonl", f"sft/{v}/train.jsonl"),
            (base / "assembly_report.json", f"sft/{v}/assembly_report.json"),
        ]
        if tok:
            files.append((d / "token_cap_report.json", f"sft/{v}/token_cap_report.json"))
        if build_path and "runs" in json.loads(build_path.read_text(encoding="utf-8")):
            files.append((build_path, f"sft/{v}/build_report.json"))
        if (base / "overlap_id_check.json").exists():
            files.append(
                (base / "overlap_id_check.json", f"sft/{v}/overlap_id_check.json")
            )
    rv = args.rl_version
    files += [
        (rl_file, f"rl/{rv}/rl_candidates.jsonl"),
        (args.rl_dir / "rl_report.json", f"rl/{rv}/rl_report.json"),
    ]
    plan = [
        {"local": str(p), "hub": h, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p, h in files
    ]
    sha_of = {f["hub"]: f["sha256"] for f in plan}
    print(
        json.dumps(
            {
                "repo": args.repo,
                "push": args.push,
                "git_commit": commit,
                "git_dirty": dirty,
                "problems": problems,
                "teacher_rows_by_api": teacher_api_rows,
                "files": plan,
            },
            indent=1,
        )
    )
    if not args.push:
        print("dry run: nothing uploaded")
        return
    if problems or dirty:
        raise SystemExit("refusing to push: fix the problems above and commit first")

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi()
    org = args.repo.split("/", 1)[0]
    info = api.whoami()
    if org not in {info.get("name")} | {o.get("name") for o in info.get("orgs") or []}:
        raise SystemExit(f"the Hugging Face token does not belong to {org!r}")
    try:
        ri = api.repo_info(args.repo, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(args.repo, repo_type="dataset", private=True)
        ri = api.repo_info(args.repo, repo_type="dataset")
    if not ri.private:
        raise SystemExit(f"{args.repo} is public; refusing to upload")
    names = ", ".join(x[0] for x in versions)
    res = api.create_commit(
        args.repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=h, path_or_fileobj=str(p)) for p, h in files
        ],
        commit_message=f"Stage 4 SFT {names} and RL candidates {rv} (git {commit[:7]})",
    )
    rev = res.oid
    with tempfile.TemporaryDirectory() as tmp:
        for f in plan:
            got = hf_hub_download(
                args.repo, f["hub"], repo_type="dataset", revision=rev, local_dir=tmp
            )
            if sha256_file(Path(got)) != f["sha256"]:
                raise SystemExit(f"download check failed for {f['hub']} at {rev}")
    # Each entry carries its own report's provenance, not the first version's.
    rows = [
        sft_manifest_row(v, d, rep, tok, sha_of[f"sft/{v}/train.jsonl"])
        for v, d, rep, _, tok, _ in versions
    ]
    rows.append(
        {
            "kind": "rl_candidates",
            "version": rv,
            "hub": f"rl/{rv}/rl_candidates.jsonl",
            "local": rl_file,
            "sha256": sha_of[f"rl/{rv}/rl_candidates.jsonl"],
            "rows": n_rl,
            "git_commit": rl["git_commit"],
            "git_dirty": rl["git_dirty"],
            "seed": rl["settings"]["seed"],
            "notes": "Stage 5 RL candidate prompts (train items); not SFT data",
        }
    )
    entries = manifest_entries(args.repo, rev, rows)
    man = Path("data/manifests/datasets.yaml")
    # Append only (the list sits at column 0 under `datasets:`), so earlier entries keep their bytes.
    text = man.read_text(encoding="utf-8")
    # A file already listed under the same name with the same sha256 (the unchanged RL list on a
    # later push) keeps its first entry, so names stay unique.
    known = {(e.get("name"), e.get("sha256")) for e in yaml.safe_load(text)["datasets"]}
    entries = [e for e in entries if (e["name"], e["sha256"]) not in known]
    if not text.endswith("\n"):
        text += "\n"
    if entries:  # safe_dump([]) would append a bare "[]" line
        man.write_text(
            text + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    assert len(yaml.safe_load(man.read_text(encoding="utf-8"))["datasets"]) >= len(
        entries
    )
    print(
        f"pushed {args.repo}@{rev}; all {len(plan)} files downloaded back and matched; "
        f"{len(entries)} entries appended to {man}"
    )


if __name__ == "__main__":
    main()
