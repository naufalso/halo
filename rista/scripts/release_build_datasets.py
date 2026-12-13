"""Build the public RISTA-Datasets and RISTA-Benchmark release folders (Dec 13).

Steps (run on prod through srun or sbatch, never on the login node):
  profile   sha256 check of every trained file, field and source counts, id checks (no text written)
  verbatim  Tier-2 web and RedSage-CFW rows of MT-v2: longest span copied from the source page
  build     parquet (zstd) per config and split under outputs/release/RISTA-Datasets/data/
  bench     parquet per CTI-19 task (dev, test) and the experimental CVE subset under
            outputs/release/RISTA-Benchmark/data/, plus the external set id maps
  scan      leak and hygiene scan of every staged parquet file

Inputs are the exact files named by the training configs:
  MT-v2   configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml
  SFT1    configs/train/halo/scaleup_sft_stage1_v3_full.yaml
  SFT2    configs/train/halo/scaleup_sft_stage2_v5_ep2_full.yaml
  RL      configs/train/halo/scaleup_rl_v5_grpo.yaml

Example:
  srun -A "$SLURM_ACCOUNT" -p prod -c 4 --mem=64G -t 60 .venv/bin/python scripts/release_build_datasets.py profile --seed 42
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CYBERCTI_ROOT", Path(__file__).resolve().parent.parent))
SU = ROOT / "outputs/scaleup"
OUT = ROOT / "outputs/release"
WORK = OUT / "_datasets_work"
DS = OUT / "RISTA-Datasets"
BM = OUT / "RISTA-Benchmark"

MT_DIR = SU / "midtrain_v2/final/v2d_g30"
INPUTS: dict[str, list[tuple[Path, Path]]] = {  # part -> [(file, SHA256SUMS that records it)]
    "mt": [(MT_DIR / f"midtrain-{i:05d}.jsonl", MT_DIR / "SHA256SUMS") for i in range(12)],
    "sft1": [(SU / "sft_stage1_v3/sft_stage1.jsonl", SU / "sft_v3_train/SHA256SUMS_stage1")],
    "sft1_cc_by_sa": [(SU / "sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl", SU / "sft_v3_train/SHA256SUMS_stage1")],
    "sft2": [(SU / "sft_stage2/final/cti_traces_v5/sft_train.jsonl", SU / "sft_stage2/final/cti_traces_v5/SHA256SUMS")],
    "sft2_cc_by_sa": [(SU / "sft_stage2/final/cti_traces_v5/sft_stage2_cc_by_sa_v5.jsonl",
                       SU / "sft_stage2/final/cti_traces_v5/SHA256SUMS")],
    "rl": [(SU / "rl_v5/train/train_items.jsonl", SU / "hub_staging/rlvr_v5/source/SHA256SUMS")],
}
# RL v5 has no SHA256SUMS next to the file; select_report.json records the same sha256 (d2d7a571...).
RL_SHA_RECORD = SU / "rl_v5/train/select_report.json"

BENCH_V2 = ROOT / "data/processed/benchmark_v2_20261212"
DEV_SUBSET = ROOT / "outputs/stage5/eval/su_v5_rl_ck200/inputs/dev"  # cap-300 dev subsets RISTA's dev eval read

LEAK = {
    "local_path": re.compile(r"/(?:home|scratch|tmp/claude)[/\w.-]*"),
    "cluster_user": re.compile(os.environ.get("RELEASE_CLUSTER_USER_RE", r"(?!)"), re.I),
    "private_repo": re.compile(r"CyberCTI-(?:Midtrain|SFT|Train|Benchmarks|runs|stage4)|RISys-Lab/CyberCTI|halo-private", re.I),
    "project_name": re.compile(r"\bCyberCTI\b"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "api_key": re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[bp]-[A-Za-z0-9-]{20,})\b"),
    "bearer": re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "own_email_domain": re.compile(os.environ.get("RELEASE_EMAIL_DOMAIN_RE", r"(?!)"), re.I),
}
ID_FLAGS = {
    "dev_or_test_id": re.compile(r"_(?:dev|test)_|(?:^|[:|])(?:dev|test)[:|]"),
    "minerva": re.compile(r"minerva", re.I),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def recorded(sums: Path, name: str) -> str | None:
    if not sums.exists():
        return None
    for ln in sums.read_text().splitlines():
        parts = ln.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0]
    return None


def git_state() -> dict:
    c = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    d = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts"], capture_output=True,
                       text=True).stdout.strip()
    return {"git_commit": c, "git_dirty_scripts": bool(d)}


def read_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def id_prefix(i: str) -> str:
    m = re.match(r"[A-Za-z_]+?(?=[_:|\-]?\d|[:|])|[A-Za-z_:]+", i or "")
    return (m.group(0) if m else "")[:40]


# ---------------------------------------------------------------- profile
def profile(args) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    rep: dict = {"seed": args.seed, **git_state(), "parts": {}}
    for part, files in INPUTS.items():
        pr: dict = {"files": [], "rows": 0, "keys": collections.Counter(), "msg_keys": collections.Counter(),
                    "roles": collections.Counter(), "source": collections.Counter(), "task": collections.Counter(),
                    "form": collections.Counter(), "license": collections.Counter(), "domain": collections.Counter(),
                    "reasoning_effort": collections.Counter(), "id_prefix": collections.Counter(),
                    "id_flags": collections.Counter(), "id_flag_samples": collections.defaultdict(list),
                    "dup_ids": 0, "nonnull_reasoning": 0, "leak": collections.Counter(),
                    "leak_samples": collections.defaultdict(list), "source_x_form": collections.Counter(),
                    "rr_keys": collections.Counter(), "rr_meta_keys": collections.Counter(),
                    "rr_split": collections.Counter(), "rr_license": collections.Counter(),
                    "rr_source": collections.Counter(), "task_x_source": collections.Counter()}
        seen: collections.Counter = collections.Counter()
        for f, sums in files:
            got = sha256(f)
            rec = recorded(sums, f.name)
            if part == "rl":
                rec2 = json.loads(RL_SHA_RECORD.read_text())["outputs"]["train_items.jsonl"]["sha256"]
                rec = rec if rec == rec2 else f"{rec} / select_report {rec2}"
            pr["files"].append({"file": str(f.relative_to(ROOT)), "sha256": got, "recorded": rec, "match": got == rec,
                                "bytes": f.stat().st_size})
            for r in read_jsonl(f):
                pr["rows"] += 1
                pr["keys"].update(r.keys())
                rid = str(r.get("id"))
                seen[(rid, r.get("sample_idx", 0))] += 1
                pr["id_prefix"][id_prefix(rid)] += 1
                for k, rx in ID_FLAGS.items():
                    if rx.search(rid):
                        pr["id_flags"][k] += 1
                        if len(pr["id_flag_samples"][k]) < 5:
                            pr["id_flag_samples"][k].append(rid)
                for k in ("source", "task", "form", "license", "domain", "reasoning_effort"):
                    if k in r:
                        v = r[k]
                        if k == "source" and isinstance(v, str) and v.startswith("nvidia/"):
                            v = v.split("|")[0]
                        pr[k][str(v)] += 1
                pr["source_x_form"][f"{r.get('source')}|{r.get('form')}"] += 1 if part == "mt" else 0
                if part != "mt":
                    pr["task_x_source"][f"{r.get('task')}|{str(r.get('source')).split('|')[0]}"] += 1
                msgs = r.get("messages") or r.get("prompt") or []
                for m in msgs:
                    pr["msg_keys"].update(m.keys())
                    pr["roles"][m.get("role")] += 1
                    if m.get("reasoning"):
                        pr["nonnull_reasoning"] += 1
                if "reward_ref" in r:
                    rr = json.loads(r["reward_ref"])
                    pr["rr_keys"].update(rr.keys())
                    meta = rr.get("meta") or {}
                    pr["rr_meta_keys"].update(meta.keys())
                    pr["rr_split"][str(rr.get("split"))] += 1
                    pr["rr_license"][str(meta.get("license") or rr.get("license"))] += 1
                    src = meta.get("source") or rr.get("source")
                    prov = rr.get("provenance")
                    if isinstance(prov, dict) and prov.get("source"):
                        src = prov["source"]
                    pr["rr_source"][str(src)] += 1
                line = json.dumps(r, ensure_ascii=False)
                for k, rx in LEAK.items():
                    hits = rx.findall(line)
                    if hits:
                        pr["leak"][k] += 1
                        if len(pr["leak_samples"][k]) < 8:
                            pr["leak_samples"][k].append({"id": rid, "hit": hits[0][:120]})
        pr["dup_ids"] = sum(1 for v in seen.values() if v > 1)
        for k, v in list(pr.items()):
            if isinstance(v, collections.Counter):
                pr[k] = dict(v.most_common())
            elif isinstance(v, collections.defaultdict):
                pr[k] = dict(v)
        rep["parts"][part] = pr
        print(part, pr["rows"], [x["match"] for x in pr["files"]], flush=True)
    (WORK / "profile.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- verbatim
WEB_SEEDS = [SU / "web/full/raw_local_never_publish/seeds.jsonl", SU / "web/full/raw_local_never_publish/seeds_tier2.jsonl",
             SU / "midtrain_v2/seeds_domain_web/seeds.jsonl"]
WORD = re.compile(r"[^\W_]+")
SPAN_N = 8


def words(s: str) -> list[str]:
    return WORD.findall((s or "").lower())


def web_kind(source: str) -> str | None:
    if source == "redsage_cfw":
        return "cfw"
    if source.startswith("web:"):
        dom = source[4:]
        return "tier1" if dom in ("cisa.gov", "nsa.gov", "media.defense.gov", "hhs.gov", "ic3.gov") else "tier2"
    if source == "cisa_advisories":
        return "cisa_aa"
    return None


def longest_copied_span(reply: list[str], src_grams: set) -> int:
    """Longest run of reply words covered by consecutive SPAN_N-grams that occur in the source (in words)."""
    best, run = 0, 0
    for i in range(len(reply) - SPAN_N + 1):
        if tuple(reply[i:i + SPAN_N]) in src_grams:
            run = run + 1 if run else SPAN_N
            best = max(best, run)
        else:
            run = 0
    return best


def verbatim(args) -> None:
    """Writes only counts and row ids (no page text) to _datasets_work/verbatim.json and verbatim_rows.jsonl."""
    need: dict[str, str] = {}
    rows = []
    for f, _ in INPUTS["mt"]:
        for r in read_jsonl(f):
            k = web_kind(r.get("source", ""))
            if not k or k == "cisa_aa":
                continue
            sid = r["id"].split("|")[0]
            reply = " ".join(m["content"] for m in r["messages"] if m["role"] == "assistant")
            rows.append((r["id"], k, r["source"], r.get("form"), sid, reply))
            need[sid] = ""
    found = 0
    for p in WEB_SEEDS:
        for s in read_jsonl(p):
            if s.get("seed_id") in need and not need[s["seed_id"]]:
                need[s["seed_id"]] = s.get("text") or ""
                found += 1
    stats: dict = collections.defaultdict(lambda: {"rows": 0, "no_seed": 0, "spans": [], "c13": []})
    out = []
    for rid, k, src, form, sid, reply in rows:
        st = stats[f"{k}|{form}"]
        st["rows"] += 1
        text = need.get(sid) or ""
        if not text:
            st["no_seed"] += 1
            out.append({"id": rid, "kind": k, "source": src, "form": form, "span": None, "c13": None})
            continue
        sw = words(text)
        grams = {tuple(sw[i:i + SPAN_N]) for i in range(len(sw) - SPAN_N + 1)}
        g13 = {tuple(sw[i:i + 13]) for i in range(len(sw) - 12)}
        rw = words(reply)
        span = longest_copied_span(rw, grams)
        r13 = [tuple(rw[i:i + 13]) for i in range(len(rw) - 12)]
        c13 = sum(g in g13 for g in r13) / len(r13) if r13 else 0.0
        st["spans"].append(span)
        st["c13"].append(c13)
        out.append({"id": rid, "kind": k, "source": src, "form": form, "span": span, "c13": round(c13, 4)})

    def q(v: list, p: float):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None

    rep = {"seed": args.seed, **git_state(), "span_ngram": SPAN_N, "seeds_found": found, "groups": {}}
    for g, st in sorted(stats.items()):
        sp, c = st["spans"], st["c13"]
        rep["groups"][g] = {"rows": st["rows"], "no_seed": st["no_seed"],
                            "span_p50": q(sp, .5), "span_p90": q(sp, .9), "span_p99": q(sp, .99), "span_max": max(sp or [0]),
                            "rows_span_ge_20": sum(x >= 20 for x in sp), "rows_span_ge_30": sum(x >= 30 for x in sp),
                            "rows_span_ge_50": sum(x >= 50 for x in sp),
                            "c13_p50": q(c, .5), "c13_p90": q(c, .9), "c13_max": max(c or [0]),
                            "rows_c13_ge_0.1": sum(x >= .1 for x in c), "rows_c13_ge_0.2": sum(x >= .2 for x in c)}
    (WORK / "verbatim.json").write_text(json.dumps(rep, indent=1))
    with open(WORK / "verbatim_rows.jsonl", "w") as w:
        for o in out:
            w.write(json.dumps(o) + "\n")
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- licences and public names
ATTACK, CWE, CAPEC = "MITRE ATT&CK Terms of Use", "MITRE CWE Terms of Use", "MITRE CAPEC Terms of Use"
CVE = "CVE Terms of Use; NVD US government work"
USGOV, NVIDIA, MISP = "US government work", "NVIDIA Open Model License", "CC0-1.0 or BSD-2-Clause"
TASK_LIC = {"t01": f"Apache-2.0 (CTID labels); {CVE}", "t02": f"Apache-2.0 (CTID labels); {CVE}",
            "t03": f"Apache-2.0 (CTID labels); {CVE}", "t04": CVE, "t05": CVE, "t06": CVE, "t07": "MIT",
            "t08": "Apache-2.0", "t09": "MIT", "t12": ATTACK, "t13": ATTACK, "t14": ATTACK, "t15": ATTACK,
            "t16": CAPEC, "t17": f"{CAPEC}; {CWE}", "t18": ATTACK, "t19": "Apache-2.0"}
TASK_SRC = {"t01": "ctid_mappings+nvd", "t02": "ctid_mappings+nvd", "t03": "ctid_mappings+nvd", "t04": "nvd",
            "t05": "nvd", "t06": "nvd", "t07": "azure_sentinel", "t08": "splunk_security_content",
            "t09": "atomic_red_team", "t12": "mitre_attack", "t13": "mitre_attack", "t14": "mitre_attack",
            "t15": "mitre_attack", "t16": "mitre_capec", "t17": "mitre_capec", "t18": "mitre_attack",
            "t19": "splunk_security_content+attack_data"}
SRC_LIC = {"nvd": CVE, "mitre_attack_enterprise_stix": ATTACK, "mitre_attack_17.1": ATTACK,
           "nist_cybersecurity_training": "CC0-1.0", "github_advisory_database": "CC-BY-4.0",
           "redsage_dump_nist_publications": USGOV, "mitre_cwe": CWE, "splunk_security_content": "Apache-2.0",
           "azure_sentinel": "MIT", "mitre_capec": CAPEC, "redsage_cfw": "ODC-By-1.0", "atomic_red_team": "MIT",
           "misp_galaxy": MISP, "cisa_advisories": USGOV, "ossem_dd": "MIT", "mitre_atlas": "Apache-2.0"}
TIER1 = ("web:cisa.gov", "web:nsa.gov", "web:media.defense.gov", "web:hhs.gov", "web:ic3.gov")
GEMMA = "google/gemma-4-26B-A4B-it"
TEACHER = {"baseten": "deepseek-ai/DeepSeek-V4.1-Flash-1017 (Baseten API)",
           "mistral": "deepseek-ai/DeepSeek-V4.1-Flash-1017 (Mistral API)"}
NEMO_SFT = "nvidia/Nemotron-Cascade-2-SFT-Data"
HF_REAL = re.compile(r"\bhf_(?![xX]{8})[A-Za-z0-9]{34}\b")
PEM_PRIV = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")


def secret_reason(s: str) -> str | None:
    """Drop reason for rows with a real-looking HF token or a PEM private-key block (upstream examples)."""
    if HF_REAL.search(s):
        return "secret_like_token"
    if PEM_PRIV.search(s):
        return "private_key_block"
    return None


def t20_origin(rid: str) -> str:
    for k in ("cyner", "azerg", "annoctr"):
        if f"_{k}" in rid:
            return k
    return "unknown"


T20_LIC = {"cyner": "MIT", "azerg": "Apache-2.0", "annoctr": "CC-BY-SA-4.0", "unknown": "UNKNOWN"}


def t21_lic(rid: str) -> tuple[str, str]:
    kind = rid.split("t21_train_", 1)[-1]
    if kind.startswith(("cwe-capec", "capec-cwe")):
        return f"{CWE}; {CAPEC}", "mitre_cwe+mitre_capec"
    if kind.startswith("cwe"):
        return CWE, "mitre_cwe"
    if kind.startswith("capec"):
        return CAPEC, "mitre_capec"
    return ATTACK, "mitre_attack"


def task_lic(task: str, rid: str) -> tuple[str, str]:
    if task == "t20":
        o = t20_origin(rid)
        return T20_LIC[o], o
    if task == "t21":
        return t21_lic(rid)
    return TASK_LIC.get(task, "UNKNOWN"), TASK_SRC.get(task, "unknown")


def v5_lic(task: str, rid: str) -> tuple[str, str]:
    if task == "v5_knowledge_mcq":
        k = rid.split("::")[1].split(":")[0]
        return {"attack": (ATTACK, "mitre_attack"), "cwe": (CWE, "mitre_cwe"), "capec": (CAPEC, "mitre_capec"),
                "cisa": (USGOV, "cisa_ics_advisories")}.get(k, ("UNKNOWN", k))
    if task == "v5_misp_mcq":
        return MISP, "misp_galaxy"
    if task in ("v5_scenario_ate", "v5_scenario_rms"):
        return ATTACK, "mitre_attack"
    if task == "general_tool_call":
        return "Apache-2.0", "synthetic_tool_items"
    if task in ("general_math", "general_math_json"):
        return "CC-BY-4.0", "nvidia/Nemotron-Cascade-RL-Math"
    return task_lic(task, rid)


def msgs_out(msgs: list, with_reasoning: bool = True) -> list[dict]:
    out = []
    for m in msgs:
        c = m.get("content")
        out.append({"role": str(m.get("role")), "content": c if isinstance(c, str) or c is None else json.dumps(c),
                    "reasoning": (m.get("reasoning") or None) if with_reasoning else None})
    return out


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def h(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=12).hexdigest()


def eval_index() -> tuple[set, set, dict]:
    """Ids and user-prompt hashes of every dev, test and benchmark item we evaluate on."""
    ids, prompts, counts = set(), set(), collections.Counter()
    files = []
    st3 = ROOT / "data/processed/stage3/2025-07-01"
    for d in (st3 / "tasks", st3 / "scaleup_t20_t21/tasks", st3 / "cc_by_sa/tasks", st3 / "scaleup_t20_t21/cc_by_sa/tasks"):
        files += [p for p in d.glob("*.jsonl") if "_dev" in p.name or "_test" in p.name]
    files += list(BENCH_V2.rglob("*.jsonl")) + list((ROOT / "data/processed/benchmarks").glob("*.jsonl"))
    for p in files:
        for r in read_jsonl(p):
            ids.add(str(r.get("id")))
            us = [m.get("content") for m in (r.get("prompt") or r.get("messages") or []) if m.get("role") == "user"]
            if us and isinstance(us[-1], str) and len(us[-1]) >= 40:
                prompts.add(h(norm(us[-1])))
            counts[str(p.relative_to(ROOT))] += 1
    return ids, prompts, {"files": len(files), "items": sum(counts.values())}


def provenance_sft2() -> dict:
    """(id, sample_idx, message hash) -> (source_api, hinted) from the files v5 was assembled from (as check 3)."""
    def mh(r):
        return hashlib.blake2b(json.dumps([(m.get("role"), m.get("content"), m.get("reasoning")) for m in r["messages"]],
                                          ensure_ascii=False).encode("utf-8"), digest_size=16).hexdigest()
    files = [SU / "sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl",
             SU / "sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl",
             SU / "v5_rows/template/annoctr_cc_by_sa_v5.jsonl",
             SU / "v5_rows/template/attack_mitigation_table_v5.jsonl",
             SU / "v5_rows/template/t14_procedure_extra_v5.jsonl"]
    files += [SU / f"v5_rows/teacher/final_v5/{n}.jsonl" for n in
              ["mcq", "misp_mcq", "scenario_ate_rms", "tool", "math_boxed", "math_json"]]
    idx = {}
    for p in files:
        for r in read_jsonl(p):
            idx[(r["id"], r.get("sample_idx", 0), mh(r))] = (r.get("source_api"), bool(r.get("hinted")))
    return {"index": idx, "mh": mh}


class Writer:
    """Streams rows into zstd parquet shards data/<config>/<split>-XXXXX-of-NNNNN.parquet."""

    def __init__(self, base: Path, config: str, split: str, schema, shard_rows: int):
        import pyarrow as pa  # noqa: F401
        self.dir = base / "data" / config
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob(f"{split}-*.parquet"):
            raise SystemExit(f"refusing to overwrite {old}; move the staging folder first")
        self.split, self.schema, self.n, self.buf, self.files, self.rows = split, schema, shard_rows, [], [], 0

    def add(self, row: dict) -> None:
        self.buf.append(row)
        if len(self.buf) >= self.n:
            self.flush()

    def flush(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.buf:
            return
        p = self.dir / f"{self.split}-tmp{len(self.files):05d}.parquet"
        pq.write_table(pa.Table.from_pylist(self.buf, schema=self.schema), p, compression="zstd",
                       compression_level=9, row_group_size=10000)
        self.rows += len(self.buf)
        self.files.append(p)
        self.buf = []

    def close(self) -> list[dict]:
        self.flush()
        out = []
        for i, p in enumerate(self.files):
            q = p.with_name(f"{self.split}-{i:05d}-of-{len(self.files):05d}.parquet")
            p.rename(q)
            out.append({"file": str(q.relative_to(q.parents[2])), "bytes": q.stat().st_size, "sha256": sha256(q)})
        return out


def schemas():
    import pyarrow as pa
    msg = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string()), ("reasoning", pa.string())]))
    pmsg = pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))
    s = pa.string()
    return {
        "mt": pa.schema([("id", s), ("source", s), ("form", s), ("generator", s), ("license", s), ("messages", msg)]),
        "sft": pa.schema([("id", s), ("task", s), ("source", s), ("generator", s), ("license", s),
                          ("thinking", pa.bool_()), ("messages", msg)]),
        "rl": pa.schema([("id", s), ("task", s), ("source", s), ("license", s), ("prompt", pmsg), ("reward", s)]),
        "bench": pa.schema([("id", s), ("task", s), ("split", s), ("prompt", pmsg), ("answer", s), ("source", s),
                            ("source_id", s), ("license", s), ("date", s), ("subset", s), ("in_task_mean", pa.bool_()),
                            ("label_source", s), ("context", s)]),
        "ext": pa.schema([("id", s), ("benchmark", s), ("prompt", pmsg), ("answer", s), ("source", s), ("source_id", s),
                          ("license", s), ("context", s)]),
    }


def unique_id(seen: collections.Counter, rid: str) -> str:
    seen[rid] += 1
    return rid if seen[rid] == 1 else f"{rid}#{seen[rid] - 1}"


# ---------------------------------------------------------------- build
def build(args) -> None:
    sch = schemas()
    ids, prompts, ev = eval_index()
    vb = {r["id"]: r for r in read_jsonl(WORK / "verbatim_rows.jsonl")}
    rep: dict = {"seed": args.seed, **git_state(), "eval_index": ev, "args": vars(args), "configs": {}}

    def start(cfg, split="train"):
        return {"rows": 0, "dropped": collections.Counter(), "by_source": collections.Counter(),
                "by_license": collections.Counter(), "by_generator": collections.Counter(),
                "by_task": collections.Counter(), "eval_id_hits": 0, "eval_prompt_hits": 0,
                "eval_prompt_hit_ids": [], "unknown_license": 0}

    def checks(st, rid, msgs):
        if rid in ids:
            st["eval_id_hits"] += 1
        for m in msgs:
            if m.get("role") == "user" and isinstance(m.get("content"), str) and h(norm(m["content"])) in prompts:
                st["eval_prompt_hits"] += 1
                if len(st["eval_prompt_hit_ids"]) < 20:
                    st["eval_prompt_hit_ids"].append(rid)
                break

    def count(st, row):
        st["rows"] += 1
        st["by_source"][row["source"]] += 1
        st["by_license"][row["license"]] += 1
        if row.get("generator"):
            st["by_generator"][row["generator"]] += 1
        if row.get("task"):
            st["by_task"][row["task"]] += 1
        if "UNKNOWN" in row["license"]:
            st["unknown_license"] += 1

    # ---- mt
    st, seen = start("mt"), collections.Counter()
    w = Writer(DS, "mt", "train", sch["mt"], 50000)
    for f, _ in INPUTS["mt"]:
        for r in read_jsonl(f):
            src, rid, line = r["source"], r["id"], json.dumps(r, ensure_ascii=False)
            if not args.no_drops:
                if (why := secret_reason(line)):
                    st["dropped"][why] += 1
                    continue
                if src == "redsage_cfw" and not args.keep_cfw:
                    st["dropped"]["redsage_cfw_unclear"] += 1
                    continue
                if rid.startswith("misp_ransomware:") and not args.keep_misp_ransomware:
                    st["dropped"]["misp_ransomware_unclear"] += 1
                    continue
                v = vb.get(rid)
                if v and v["kind"] in ("tier2", "cfw") and (v["span"] or 0) >= args.max_copied_words:
                    st["dropped"][f"{v['kind']}_copied_span_ge_{args.max_copied_words}"] += 1
                    continue
            if r.get("form") == "general":
                lic, gen, src_pub = NVIDIA, f"upstream ({NEMO_SFT}, reasoning removed)", f"{NEMO_SFT}:{r.get('domain')}"
            elif src.startswith("web:"):
                lic = USGOV if src in TIER1 else "Apache-2.0 (facts synthesized from a vendor report; no source text)"
                gen, src_pub = f"{GEMMA} (rewrite)", src
            else:
                lic, gen, src_pub = SRC_LIC.get(src, "UNKNOWN"), f"{GEMMA} (rewrite)", src
            row = {"id": unique_id(seen, rid), "source": src_pub, "form": r.get("form"), "generator": gen,
                   "license": lic, "messages": msgs_out(r["messages"], False)}
            checks(st, rid, r["messages"])
            count(st, row)
            w.add(row)
    st["files"] = w.close()
    rep["configs"]["mt"] = st
    print("mt", st["rows"], dict(st["dropped"]), flush=True)

    # ---- sft1 (main and CC-BY-SA)
    for part, cfg in (("sft1", "sft1"), ("sft1_cc_by_sa", "sft1_cc_by_sa")):
        st, seen = start(cfg), collections.Counter()
        w = Writer(DS, cfg, "train", sch["sft"], 100000)
        for f, _ in INPUTS[part]:
            for r in read_jsonl(f):
                src, task, rid = r["source"], r["task"], r["id"]
                if not args.no_drops and (why := secret_reason(json.dumps(r, ensure_ascii=False))):
                    st["dropped"][why] += 1
                    continue
                if task.startswith("general_"):
                    lic, gen, src_pub = NVIDIA, f"upstream ({NEMO_SFT}, reasoning removed)", f"{NEMO_SFT}:{src}"
                elif src in ("github_advisory_database", "mitre_attack_17.1", "mitre_cwe", "mitre_capec"):
                    lic, gen, src_pub = SRC_LIC[src], "template (gold label, no model)", src
                    if src == "github_advisory_database":
                        lic = "CC-BY-4.0 (GitHub Advisory Database)"
                else:
                    lic, src_pub = task_lic(task, rid)
                    gen = "template (gold label, no model)"
                row = {"id": unique_id(seen, rid), "task": task, "source": src_pub, "generator": gen, "license": lic,
                       "thinking": False, "messages": msgs_out(r["messages"], False)}
                checks(st, rid, r["messages"])
                count(st, row)
                w.add(row)
        st["files"] = w.close()
        rep["configs"][cfg] = st
        print(cfg, st["rows"], dict(st["dropped"]), flush=True)

    # ---- sft2 (main and CC-BY-SA)
    prov = provenance_sft2()
    for part, cfg in (("sft2", "sft2"), ("sft2_cc_by_sa", "sft2_cc_by_sa")):
        st, seen = start(cfg), collections.Counter()
        st["provenance_unmatched"] = 0
        st["teacher_hint_rows"] = 0
        w = Writer(DS, cfg, "train", sch["sft"], 100000)
        for f, _ in INPUTS[part]:
            for r in read_jsonl(f):
                src, task, rid = r["source"], r["task"], r["id"]
                if not args.no_drops and (why := secret_reason(json.dumps(r, ensure_ascii=False))):
                    st["dropped"][why] += 1
                    continue
                key = (rid, r.get("sample_idx", 0), prov["mh"](r))
                api, hinted = prov["index"].get(key, ("unmatched", False))
                if api == "unmatched":
                    st["provenance_unmatched"] += 1
                if src.startswith("nvidia/"):
                    lic, src_pub = NVIDIA, f"{NEMO_SFT}:{src.split('|')[1] if '|' in src else src}"
                elif src.startswith("template"):
                    lic, src_pub = (ATTACK, "mitre_attack") if task == "t14" else task_lic(task, rid)
                else:
                    lic, src_pub = v5_lic(task, rid)
                if api in TEACHER:
                    gen = TEACHER[api]
                elif src.startswith("template"):
                    gen = "template (gold label, no model)"
                else:
                    gen = GEMMA
                if part.endswith("cc_by_sa"):  # AnnoCTR train text, and AZERG AnnoCTRPlus rows built on it
                    lic = "CC-BY-SA-4.0"
                st["teacher_hint_rows"] += int(hinted)
                row = {"id": unique_id(seen, rid), "task": task, "source": src_pub, "generator": gen, "license": lic,
                       "thinking": True, "messages": msgs_out(r["messages"], True)}
                checks(st, rid, r["messages"])
                count(st, row)
                w.add(row)
        st["files"] = w.close()
        rep["configs"][cfg] = st
        print(cfg, st["rows"], dict(st["dropped"]), st["provenance_unmatched"], flush=True)

    # ---- rl
    st, seen = start("rl"), collections.Counter()
    w = Writer(DS, "rl", "train", sch["rl"], 100000)
    for f, _ in INPUTS["rl"]:
        for r in read_jsonl(f):
            rr = json.loads(r["reward_ref"])
            meta = rr.get("meta") or {}
            src = meta.get("source") or rr.get("source") or "unknown"
            lic = meta.get("license") or rr.get("license") or "UNKNOWN"
            lic = {"odc-by": "ODC-By-1.0", "cc-by-4.0": "CC-BY-4.0",
                   "CVE Terms of Use (CVE text); NVD data (US government, public)": CVE,
                   "Apache-2.0 (CTID labels); CVE Terms of Use (CVE text)": TASK_LIC["t01"]}.get(lic, lic)
            if r["task"] == "t20":
                o = t20_origin(r["id"])
                lic, src = T20_LIC[o], o
            reward = {k: v for k, v in rr.items() if k not in ("prompt", "split", "meta", "id", "license", "source")}
            if meta:
                reward["source_id"] = meta.get("source_id")
                reward["date"] = meta.get("date")
                reward["context"] = scrub(meta.get("extra"))
            row = {"id": unique_id(seen, r["id"]), "task": r["task"], "source": src, "license": lic,
                   "prompt": [{"role": m["role"], "content": m["content"]} for m in r["prompt"]],
                   "reward": json.dumps(reward, ensure_ascii=False)}
            checks(st, r["id"], r["prompt"])
            count(st, row)
            w.add(row)
    st["files"] = w.close()
    rep["configs"]["rl"] = st
    print("rl", st["rows"], flush=True)

    for c in rep["configs"].values():
        for k, v in list(c.items()):
            if isinstance(v, collections.Counter):
                c[k] = dict(v.most_common())
    (WORK / "build_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


# ---------------------------------------------------------------- bench
CTI19 = [("t01", "cve_technique"), ("t02", "cve_primary_impact"), ("t03", "cve_secondary_impact"), ("t04", "cve_cwe"),
         ("t05", "cvss_v31"), ("t06", "cvss_v40"), ("t07", "kql_technique"), ("t08", "spl_technique"),
         ("t09", "atomic_technique"), ("t10", "sigmahq_rule_technique"), ("t11", "sigmahq_rule_tactics"),
         ("t12", "procedure_technique"), ("t13", "procedure_tactics"), ("t14", "procedure_mitigations"),
         ("t15", "attribution"), ("t16", "capec_example_pattern"), ("t17", "capec_cwe"), ("t18", "actor_profile"),
         ("t19", "sigma_rule_writing")]
DEV_ONLY = [("t20", "cti_ner"), ("t21", "catalog_mcq")]
EXT_REHOST = {"ifeval": "IFEval", "mmlu_pro": "MMLU-Pro (500-item sample)", "math500": "MATH-500",
              "bfcl": "BFCL v3 simple", "refusal_set": "XSTest (450 prompts)", "cybermetric_500": "CyberMetric-500"}


INTERNAL = re.compile(os.environ.get("RELEASE_INTERNAL_RE", r"/scratch/|\bCyberCTI\b|halo-private"), re.I)


def scrub(o):
    """Drop context entries that point at internal paths, accounts or repo names (e.g. review-note paths)."""
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if not (isinstance(v, str) and INTERNAL.search(v))}
    if isinstance(o, list):
        return [scrub(v) for v in o if not (isinstance(v, str) and INTERNAL.search(v))]
    return o


def bench_row(r: dict, default_mean: bool = True) -> dict:
    meta = r.get("meta") or {}
    ex = scrub(dict(meta.get("extra") or {}))
    return {"id": r["id"], "task": r["task"], "split": r["split"],
            "prompt": [{"role": m["role"], "content": m["content"]} for m in r["prompt"]], "answer": r["answer"],
            "source": meta.get("source"), "source_id": str(meta.get("source_id")), "license": meta.get("license"),
            "date": meta.get("date"), "subset": ex.get("subset", "frozen_v1" if r["split"] == "test" else r["split"]),
            "in_task_mean": bool(ex.get("in_task_mean", default_mean)), "label_source": ex.get("label_source"),
            "context": json.dumps(ex, ensure_ascii=False)}


def bench(args) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    sch = schemas()
    rep: dict = {"seed": args.seed, **git_state(), "configs": {}}
    sums = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in (BENCH_V2 / "SHA256SUMS").read_text().splitlines() if ln.strip()}

    def write(cfg, split, rows, schema):
        d = BM / "data" / cfg
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{split}.parquet"
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), p, compression="zstd", compression_level=9)
        rep["configs"].setdefault(cfg, {})[split] = {
            "rows": len(rows), "bytes": p.stat().st_size, "sha256": sha256(p),
            "subsets": dict(collections.Counter(x.get("subset") for x in rows if "subset" in x)),
            "licenses": dict(collections.Counter(x["license"] for x in rows)),
            "in_task_mean_false": sum(1 for x in rows if x.get("in_task_mean") is False)}

    for t, name in CTI19:
        tf = BENCH_V2 / "tasks" / (f"sigmahq_{t}_test.jsonl" if t in ("t10", "t11") else f"{t}_test.jsonl")
        rel = str(tf.relative_to(BENCH_V2))
        assert sha256(tf) == sums.get(rel), f"sha mismatch {rel}"
        write(name, "test", [bench_row(r) for r in read_jsonl(tf)], sch["bench"])
        df = DEV_SUBSET / "subset" / f"{t}_dev.clean.jsonl"
        if df.exists():
            write(name, "dev", [bench_row(r) for r in read_jsonl(df)], sch["bench"])
    for t, name in DEV_ONLY:
        write(name, "dev", [bench_row(r) for r in read_jsonl(DEV_SUBSET / "subset" / f"{t}_dev.clean.jsonl")], sch["bench"])
    exp = []
    for t in ("t01", "t02", "t03"):
        tf = BENCH_V2 / "experimental" / f"{t}_test.jsonl"
        assert sha256(tf) == sums.get(str(tf.relative_to(BENCH_V2))), f"sha mismatch {tf}"
        exp += [bench_row(r, default_mean=False) for r in read_jsonl(tf)]
    assert all(not x["in_task_mean"] for x in exp)
    write("cve_experimental", "test", exp, sch["bench"])
    for b, label in EXT_REHOST.items():
        rows = []
        for r in read_jsonl(ROOT / "data/processed/benchmarks" / f"{b}.jsonl"):
            meta = r.get("meta") or {}
            rows.append({"id": r["id"], "benchmark": label,
                         "prompt": [{"role": m["role"], "content": m["content"]} for m in r["prompt"]],
                         "answer": r["answer"] if isinstance(r["answer"], str) else json.dumps(r["answer"]),
                         "source": meta.get("source"), "source_id": str(meta.get("source_id")),
                         "license": meta.get("license"), "context": json.dumps(scrub(meta.get("extra") or {}), ensure_ascii=False)})
        write("ext_" + {"refusal_set": "xstest", "mmlu_pro": "mmlu_pro_500", "bfcl": "bfcl_v3_simple"}.get(b, b), "test", rows, sch["ext"])
    (WORK / "bench_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: {s: v["rows"] for s, v in d.items()} for k, d in rep["configs"].items()}))


# ---------------------------------------------------------------- scan
STRICT = {"cluster_path": re.compile(os.environ.get("RELEASE_CLUSTER_PATH_RE", r"(?!)")), "home_user": re.compile(os.environ.get("RELEASE_HOME_USER_RE", r"(?!)")),
          "cluster_user": LEAK["cluster_user"], "private_repo": LEAK["private_repo"], "project_name": LEAK["project_name"],
          "own_email_domain": LEAK["own_email_domain"], "hf_token_real": HF_REAL,
          "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")}
SOFT = {"email": LEAK["email"], "api_key_like": LEAK["api_key"], "bearer": LEAK["bearer"],
        "home_path": re.compile(r"/home/[\w.-]+"), "onion_url": re.compile(r"\b[a-z2-7]{16,56}\.onion\b")}


def scan(args) -> None:
    import pyarrow.parquet as pq
    rep: dict = {"seed": args.seed, **git_state(), "repos": {}}
    for base in (DS, BM):
        r_ = rep["repos"][base.name] = {}
        for p in sorted((base / "data").rglob("*.parquet")):
            cfg = p.parent.name
            c = r_.setdefault(cfg, {"rows": 0, "bytes": 0, "strict": collections.Counter(), "soft": collections.Counter(),
                                    "strict_samples": [], "soft_samples": collections.defaultdict(list)})
            pf = pq.ParquetFile(p)
            c["bytes"] += p.stat().st_size
            for b in pf.iter_batches(batch_size=5000):
                for row in b.to_pylist():
                    c["rows"] += 1
                    line = json.dumps(row, ensure_ascii=False)
                    for k, rx in STRICT.items():
                        m = rx.search(line)
                        if m:
                            c["strict"][k] += 1
                            if len(c["strict_samples"]) < 20:
                                c["strict_samples"].append({"id": row.get("id"), "kind": k, "hit": m.group(0)[:80]})
                    for k, rx in SOFT.items():
                        m = rx.search(line)
                        if m:
                            c["soft"][k] += 1
                            if len(c["soft_samples"][k]) < 5:
                                c["soft_samples"][k].append({"id": row.get("id"), "hit": m.group(0)[:80]})
            print(p.relative_to(OUT), c["rows"], flush=True)
        for c in r_.values():
            c["strict"], c["soft"], c["soft_samples"] = dict(c["strict"]), dict(c["soft"]), dict(c["soft_samples"])
        r_["_total_bytes"] = sum(v["bytes"] for k, v in r_.items() if not k.startswith("_"))
    (WORK / "scan_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({b: {k: (v if k.startswith("_") else {"rows": v["rows"], "bytes": v["bytes"], "strict": v["strict"]})
                          for k, v in r.items()} for b, r in rep["repos"].items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["profile", "verbatim", "build", "bench", "scan"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-cfw", action="store_true", help="keep the RedSage-CFW rewrites in mt (default: dropped)")
    ap.add_argument("--keep-misp-ransomware", action="store_true",
                    help="keep the MISP ransomware-cluster rewrites in mt (default: dropped)")
    ap.add_argument("--max-copied-words", type=int, default=20,
                    help="drop Tier-2 and CFW rows whose longest span copied from the page has this many words")
    ap.add_argument("--no-drops", action="store_true",
                    help="keep every trained row for exact replication (disables CFW, MISP, copied-span and secret-pattern drops)")
    args = ap.parse_args()
    {"profile": profile, "verbatim": verbatim, "build": build, "bench": bench, "scan": scan}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
