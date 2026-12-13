"""Subject keys of training sets and the subject check of candidates and items.

Ported from the Phase 1 subject inventory scripts ``subject_lib.py``, ``index_sets.py`` and
``subject_check.py`` (``outputs/benchmark_scaleup/audit/subject_inventory``, repo commit 7541b40).
The extraction and matching rules are unchanged; the index folder is a parameter instead of the
script's own folder. Only keys, counts and row ids are written, never row text.

Stdlib only. Run only through Slurm.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

CUTOFF = "2025-07-01"
CONTENT_CLASSES = ("cve", "ghsa", "advisory", "attack_id", "capec", "uuid")
SUBJECT_FIELDS = ("cve", "ghsa", "advisory", "attack_id", "capec", "names", "strings")
COUNTED_ROLES = ("training", "web_seed")
# Our own train and dev splits are the source of the SFT and RL gold rows, so a subject key found
# there fails the gate (Phase 1 reported it in its own column).
COUNTED_SETS_EXTRA = ("frozen_train_dev",)
EXAMPLES = 20

DASHES = {ord(c): "-" for c in "‐‑‒–—―−﹘﹣－"}
CVE_RE = re.compile(r"(?<![A-Za-z0-9])CVE[ _-]{0,3}((?:19|20)\d{2})[ _-]{1,3}(\d{4,7})(?![0-9])", re.IGNORECASE)
GHSA_RE = re.compile(r"(?<![A-Za-z0-9])GHSA((?:-[0-9a-z]{4}){3})(?![A-Za-z0-9])", re.IGNORECASE)
ADVISORY_RE = re.compile(r"(?<![A-Za-z0-9])AA(\d{2}-\d{3}[A-Z]?)(?![A-Za-z0-9])", re.IGNORECASE)
ATTACK_ID_RE = re.compile(r"(?<![A-Za-z0-9])([GCS]\d{4})(?![A-Za-z0-9])")
TECH_RE = re.compile(r"(?<![A-Za-z0-9])(T\d{4}(?:\.\d{3})?|TA\d{4})(?![A-Za-z0-9])")
CAPEC_RE = re.compile(r"(?<![A-Za-z0-9])CAPEC[ _-]?(\d{1,4})(?![0-9])", re.IGNORECASE)
CAPEC_URL_RE = re.compile(r"capec\.mitre\.org/data/definitions/(\d{1,4})\.html", re.IGNORECASE)
UUID_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
CITATION_RE = re.compile(r"\s*\(citation:[^)]*\)", re.IGNORECASE)
ATTACK_ID_FULL = re.compile(r"[GCS]\d{4}")
SKIP_KEYS = {"role", "reasoning_effort"}


def norm(text: str) -> str:
    """Unify dash characters and collapse every run of whitespace to one space."""
    return " ".join(text.translate(DASHES).split())


def lower_same_length(text: str) -> str:
    low = text.lower()
    if len(low) == len(text):
        return low
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def clean_attack_text(low: str) -> str:
    """Resolve markdown links and drop ATT&CK citation tags (input already lower case)."""
    if "](" in low:
        low = MD_LINK_RE.sub(r"\1", low)
    if "(citation:" in low:
        low = CITATION_RE.sub("", low)
    return " ".join(low.split())


def walk(obj, out: list[str]) -> None:
    """Every string value of a row, including JSON documents stored inside a string."""
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in "{[" and s[-1:] in "}]":
            try:
                walk(json.loads(s), out)
                return
            except (ValueError, RecursionError):
                pass
        if obj:
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP_KEYS:
                walk(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk(v, out)


def row_text(row) -> str:
    out: list[str] = []
    walk(row, out)
    return " ¦ ".join(norm(s) for s in out)


class TermMatcher:
    """Whole-word substring matching for many terms (alphanumeric boundaries)."""

    def __init__(self, terms) -> None:
        self.by_first: dict[str, list[tuple[str, frozenset]]] = {}
        self.no_token: list[str] = []
        for t in terms:
            toks = TOKEN_RE.findall(t)
            if not toks:
                self.no_token.append(t)
                continue
            self.by_first.setdefault(toks[0], []).append((t, frozenset(toks)))

    def find(self, low: str, tokens: set[str] | None = None) -> dict[str, list[int]]:
        """term -> start offsets of its whole-word occurrences in ``low``."""
        if tokens is None:
            tokens = set(TOKEN_RE.findall(low))
        hits: dict[str, list[int]] = {}
        cands = [t for tok in tokens & self.by_first.keys() for t, need in self.by_first[tok] if need <= tokens]
        cands += self.no_token
        n = len(low)
        for term in cands:
            start = low.find(term)
            while start != -1:
                end = start + len(term)
                left_ok = start == 0 or not (low[start - 1].isalnum() and term[0].isalnum())
                right_ok = end == n or not (low[end].isalnum() and term[-1].isalnum())
                if left_ok and right_ok:
                    hits.setdefault(term, []).append(start)
                start = low.find(term, start + 1)
        return hits


def extract_content(text: str, attack_ids: set[str]) -> dict[str, set[str]]:
    return {
        "cve": {f"CVE-{y}-{n}" for y, n in CVE_RE.findall(text)},
        "ghsa": {"GHSA" + g.lower() for g in GHSA_RE.findall(text)},
        "advisory": {"AA" + a.upper() for a in ADVISORY_RE.findall(text)},
        "attack_id": {a for a in ATTACK_ID_RE.findall(text) if a in attack_ids},
        "capec": {f"CAPEC-{int(c)}" for c in CAPEC_RE.findall(text) + CAPEC_URL_RE.findall(text)},
        "uuid": {u.lower() for u in UUID_RE.findall(text)},
    }


def chunk_ranges(paths: list[str], chunk_bytes: int = 24 << 20) -> list[tuple[str, int, int]]:
    out = []
    for p in paths:
        size = os.path.getsize(p)
        for start in range(0, size, chunk_bytes):
            out.append((p, start, min(start + chunk_bytes, size)))
    return out


def iter_range(path: str, start: int, end: int, with_offset: bool = False):
    """Lines (split on \\n only) whose first byte lies in [start, end).

    With ``with_offset`` yields (byte offset, line).
    """
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()
        pos = f.tell()
        while pos < end:
            line = f.readline()
            if not line:
                break
            here = pos
            pos += len(line)
            if line.strip():
                yield (here, line) if with_offset else line


def count_rows(path: str) -> int:
    n = 0
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_stamp(path: str) -> list:
    st = os.stat(path)
    return [path, st.st_size, time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))]


def expand(paths):
    out = []
    for p in paths:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit(f"no file matches {p}")
        out.extend(hits)
    return out


def is_ready(spec: dict) -> bool:
    """A set marked ``pending`` is indexed only once its ``ready_when`` file and all its paths exist."""
    if not spec.get("pending"):
        return True
    marker = spec.get("ready_when")
    if marker and not os.path.exists(marker):
        return False
    return all(glob.glob(p) for p in spec["paths"])


def ready_specs(specs: list[dict]) -> list[dict]:
    return [s for s in specs if is_ready(s)]


# ---------------------------------------------------------------------------
# Scan of extra terms (names or strings that are not in the precomputed dictionary)

_EXTRA: TermMatcher | None = None


def _init_extra(terms) -> None:
    global _EXTRA
    _EXTRA = TermMatcher(terms)


def _scan_extra_chunk(job):
    setname, path, start, end = job
    counts: Counter = Counter()
    for line in iter_range(path, start, end):
        low = lower_same_length(row_text(json.loads(line)))
        tokens = set(TOKEN_RE.findall(low))
        hits = set(_EXTRA.find(low, tokens))
        if "](" in low or "(citation:" in low:
            hits |= set(_EXTRA.find(clean_attack_text(low)))
        for term in hits:
            counts[term] += 1
    return setname, dict(counts)


def scan_terms(sets: dict[str, list[str]], terms: list[str], cpus: int) -> dict[str, dict[str, int]]:
    """For lower-cased, whitespace-normalised terms: set name -> term -> rows holding it."""
    jobs = [(name, p, s, e) for name, paths in sets.items() for p, s, e in chunk_ranges(paths)]
    jobs.sort(key=lambda j: j[3] - j[2], reverse=True)
    out: dict[str, Counter] = {name: Counter() for name in sets}
    with Pool(cpus, initializer=_init_extra, initargs=(terms,)) as pool:
        for name, counts in pool.imap_unordered(_scan_extra_chunk, jobs):
            out[name].update(counts)
    return {name: dict(c) for name, c in out.items()}


# ---------------------------------------------------------------------------
# Indexing (port of index_sets.py)

G: dict = {}


def init_index_worker(index_dir: str):
    here = Path(index_dir)
    ctx = json.loads((here / "context.json").read_text(encoding="utf-8"))
    names = json.loads((here / "names_dictionary.json").read_text(encoding="utf-8"))
    G.update(
        attack_ids=set(ctx["attack_ids"]),
        names=names,
        matcher=TermMatcher(names),
        post_cves=set(ctx["post_cves"]),
        pre_cves=set(ctx["pre_cves"]),
        post_objects=ctx["post_objects"],
        new_since_171=ctx["new_since_171"],
        post_names=ctx["post_names"],
        post_tech=set(ctx["post_technique_ids"]),
        snippets=ctx["description_snippets"],
        snippet_matcher=TermMatcher(ctx["description_snippets"]),
    )


def empty_stats():
    return {
        "rows": 0,
        "keys": {c: Counter() for c in CONTENT_CLASSES},
        "names_ci": Counter(),
        "names_cs": Counter(),
        "flags": {},
        "origin_rows": Counter(),
        "task_rows": Counter(),
        "kind_rows": Counter(),
        "t15_description_rows": 0,
        "group_alias_rows": 0,
        "undated": Counter(),
        "date_field_rows": Counter(),
    }


def add_flag(st, flag, origin, task, rid, keys):
    f = st["flags"].setdefault(flag, {"rows": 0, "origin": Counter(), "task": Counter(), "keys": Counter(),
                                       "examples": []})
    f["rows"] += 1
    f["origin"][origin] += 1
    if task:
        f["task"][task] += 1
    f["keys"].update(keys)
    if len(f["examples"]) < EXAMPLES:
        f["examples"].append(rid)


def index_chunk(job):
    path, start, end = job
    st = empty_stats()
    for line in iter_range(path, start, end):
        row = json.loads(line)
        st["rows"] += 1
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        extra = meta.get("extra") if isinstance(meta.get("extra"), dict) else {}
        origin = str(row.get("source") or meta.get("source") or row.get("domain") or "")
        task = str(row.get("task") or "")
        rid = str(row.get("id") or row.get("seed_id") or row.get("key") or "")
        st["origin_rows"][origin] += 1
        if task:
            st["task_rows"][task] += 1
            if extra.get("kind"):
                st["kind_rows"][f"{task}:{extra['kind']}"] += 1
            if task == "t15" and "_desc" in rid:
                st["t15_description_rows"] += 1
        if "group_alias" in rid or "group_alias" in origin:
            st["group_alias_rows"] += 1
        if "date" in row or "date" in meta:
            st["date_field_rows"][origin] += 1
            if not (row.get("date") or meta.get("date")):
                st["undated"][origin] += 1

        text = row_text(row)
        found = extract_content(text, G["attack_ids"])
        for cls, vals in found.items():
            st["keys"][cls].update(vals)

        low = lower_same_length(text)
        tokens = set(TOKEN_RE.findall(low))
        hits = G["matcher"].find(low, tokens)
        for name, positions in hits.items():
            st["names_ci"][name] += 1
            forms = G["names"][name]["forms"]
            if any(text[p : p + len(name)] in forms for p in positions):
                st["names_cs"][name] += 1

        post = found["cve"] & G["post_cves"]
        if post:
            add_flag(st, "post_cutoff_cve", origin, task, rid, post)
        unknown = found["cve"] - G["post_cves"] - G["pre_cves"]
        if unknown:
            add_flag(st, "cve_not_in_nvd", origin, task, rid, unknown)
        by_kind: dict[str, dict[str, set]] = {}
        for i in found["attack_id"]:
            o = G["post_objects"].get(i)
            if o:
                by_kind.setdefault(o["kind"], {}).setdefault("id", set()).add(i)
        for name in hits.keys() & G["post_names"].keys():
            e = G["post_names"][name]
            how = "name_known_before_cutoff" if e["in_misp_pre_cutoff"] else "name"
            by_kind.setdefault(e["kind"], {}).setdefault(how, set()).add(e["id"])
        for kind, hows in by_kind.items():
            allk = set().union(*hows.values())
            add_flag(st, f"post_cutoff_{kind}", origin, task, rid, allk)
            for how, ids in hows.items():
                add_flag(st, f"post_cutoff_{kind}_by_{how}", origin, task, rid, ids)
        either = set().union(*(v for k in ("group", "campaign") for v in by_kind.get(k, {}).values()))
        if either:
            add_flag(st, "post_cutoff_group_or_campaign", origin, task, rid, either)
        newer = {i for i in found["attack_id"] if i in G["new_since_171"] and i not in G["post_objects"]}
        if newer:
            add_flag(st, "id_not_in_17.1_but_created_before_cutoff", origin, task, rid, newer)
        tech = set(TECH_RE.findall(text)) & G["post_tech"]
        if tech:
            add_flag(st, "post_cutoff_technique_or_tactic_id", origin, task, rid, tech)
        desc_low = clean_attack_text(low) if ("](" in low or "(citation:" in low) else low
        snips = G["snippet_matcher"].find(desc_low)
        if snips:
            ids = {G["snippets"][s] for s in snips}
            add_flag(st, "attack_group_or_campaign_description_text", origin, task, rid, ids)
            if ids & G["post_objects"].keys():
                add_flag(st, "post_cutoff_description_text", origin, task, rid, ids & G["post_objects"].keys())
    return path, st


def _merge(a, b):
    if isinstance(a, Counter):
        a.update(b)
        return a
    if isinstance(a, dict):
        for k, v in b.items():
            a[k] = _merge(a[k], v) if k in a else v
        return a
    if isinstance(a, list):
        return (a + b)[:EXAMPLES]
    return a + b


def _ordered(counter):
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def _plain(obj):
    if isinstance(obj, Counter):
        return _ordered(obj)
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    return obj


def index_one(pool, spec, names, index_dir: Path):
    t0 = time.time()
    paths = expand(spec["paths"])
    jobs = chunk_ranges(paths)
    total = empty_stats()
    per_file: Counter = Counter()
    per_file_counts: dict[str, Counter] = {p: Counter() for p in paths}
    for path, st in pool.imap_unordered(index_chunk, jobs):
        per_file[path] += st["rows"]
        per_file_counts[path]["undated"] += sum(st["undated"].values())
        for flag, v in st["flags"].items():
            per_file_counts[path][flag] += v["rows"]
        total = _merge(total, st)
    expected = {p: n for p, n in zip(paths, pool.map(count_rows, paths))}
    if {p: per_file[p] for p in paths} != expected:
        raise SystemExit(f"{spec['name']}: indexed rows {dict(per_file)} differ from file rows {expected}")
    keys = {"set": spec["name"], "role": spec["role"], "rows": total["rows"]}
    for cls in CONTENT_CLASSES:
        keys[cls] = _ordered(total["keys"][cls])
    for label, amb in (("names", False), ("names_ambiguous", True)):
        keys[label] = {
            n: {"rows": c, "rows_case_sensitive": total["names_cs"].get(n, 0)}
            for n, c in _ordered(total["names_ci"]).items() if names[n]["ambiguous"] == amb
        }
    files = [
        {"path": p, "realpath": os.path.realpath(p), "rows": per_file[p], "bytes": os.path.getsize(p),
         "counts": dict(per_file_counts[p]),
         "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))}
        for p in paths
    ]
    raw = {**spec, "cutoff": CUTOFF, "rows": total["rows"], "files": files,
           "distinct_keys": {c: len(keys[c]) for c in (*CONTENT_CLASSES, "names", "names_ambiguous")},
           "seconds": round(time.time() - t0, 1),
           "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for field in ("flags", "origin_rows", "task_rows", "kind_rows", "undated", "date_field_rows"):
        raw[field] = _plain(total[field])
    for f in raw["flags"].values():
        f["distinct_keys"] = len(f["keys"])
    raw["t15_description_rows"] = total["t15_description_rows"]
    raw["group_alias_rows"] = total["group_alias_rows"]
    (index_dir / "keys" / f"{spec['name']}.json").write_text(json.dumps(keys, ensure_ascii=False), encoding="utf-8")
    (index_dir / "raw" / f"{spec['name']}.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False),
                                                            encoding="utf-8")
    print(f"{spec['name']}: {total['rows']} rows, {raw['seconds']}s", flush=True)


def changed_sets(index_dir: Path, specs) -> list[str]:
    """Sets whose raw/<set>.json is missing or whose files differ in path, bytes or minute mtime."""
    out = []
    for spec in specs:
        raw_path = index_dir / "raw" / f"{spec['name']}.json"
        if not raw_path.is_file():
            out.append(spec["name"])
            continue
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        old = {f["path"]: (f["bytes"], f["modified"]) for f in raw["files"]}
        try:
            paths = expand(spec["paths"])
        except SystemExit:
            out.append(spec["name"])
            continue
        now = {p: (os.path.getsize(p), time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))))
               for p in paths}
        if now != old:
            out.append(spec["name"])
    return out


def index_sets(index_dir: str | Path, spec_path: str | Path, sets: list[str] | None, cpus: int) -> None:
    index_dir = Path(index_dir)
    (index_dir / "keys").mkdir(exist_ok=True)
    (index_dir / "raw").mkdir(exist_ok=True)
    specs = ready_specs(json.loads(Path(spec_path).read_text(encoding="utf-8"))["sets"])
    names = json.loads((index_dir / "names_dictionary.json").read_text(encoding="utf-8"))
    with Pool(cpus, initializer=init_index_worker, initargs=(str(index_dir),)) as pool:
        for spec in specs:
            if sets is None or spec["name"] in sets:
                index_one(pool, spec, names, index_dir)
    write_training_sets(index_dir, specs)


def write_training_sets(index_dir: Path, specs):
    out = []
    for spec in specs:
        path = index_dir / "raw" / f"{spec['name']}.json"
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        out.append({
            "name": spec["name"], "role": spec["role"], "paths": [f["path"] for f in raw["files"]],
            "rows": raw["rows"], "bytes": sum(f["bytes"] for f in raw["files"]),
            "modified": max(f["modified"] for f in raw["files"]), "used_by": spec["used_by"],
            "files": raw["files"], "note": spec.get("note", ""),
            "indexed_at": raw.get("indexed_at", "Phase 1 (Dec 10 before 12:13)"),
        })
    (index_dir / "training_sets.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# The join (port of subject_check.py) with the gate rules


def term(s: str) -> str:
    return lower_same_length(norm(s))


def canon(cls: str, value: str) -> tuple[str, str]:
    """(index class, key) for one subject value. Unparsed values are searched as strings."""
    v = norm(str(value))
    if cls == "cve" and (m := CVE_RE.search(v)):
        return "cve", f"CVE-{m.group(1)}-{m.group(2)}"
    if cls == "ghsa" and (m := GHSA_RE.search(v)):
        return "ghsa", "GHSA" + m.group(1).lower()
    if cls == "advisory" and (m := ADVISORY_RE.search(v)):
        return "advisory", "AA" + m.group(1).upper()
    if cls == "attack_id" and ATTACK_ID_FULL.fullmatch(v.upper()):
        return "attack_id", v.upper()
    if cls == "capec" and (m := CAPEC_RE.search(v) or re.fullmatch(r"(\d{1,4})", v)):
        return "capec", f"CAPEC-{int(m.group(1))}"
    if cls == "strings":
        if UUID_RE.fullmatch(v):
            return "uuid", v.lower()
        for other, rx in (("cve", CVE_RE), ("ghsa", GHSA_RE), ("advisory", ADVISORY_RE)):
            if rx.fullmatch(v):
                return canon(other, v)
        return "strings", term(v)
    if cls == "names":
        return "names", term(v)
    return "strings", term(v)


def subject_keys(subj: dict, where: str) -> set[tuple[str, str]]:
    if not isinstance(subj, dict) or set(subj) - set(SUBJECT_FIELDS):
        raise ValueError(f"{where}: bad subject keys {list(subj or {})}")
    keys = set()
    for cls in SUBJECT_FIELDS:
        vals = subj.get(cls) or []
        if not isinstance(vals, list):
            raise ValueError(f"{where}: subject.{cls} is not a list")  # noqa: TRY004
        for v in vals:
            if str(v).strip():
                k = canon(cls, v)
                if k[1]:
                    keys.add(k)
    return keys


class Index:
    """The subject index of one folder: set roles, paths, keys, names dictionary and context."""

    def __init__(self, index_dir: str | Path) -> None:
        self.dir = Path(index_dir)
        self.sets = json.loads((self.dir / "training_sets.json").read_text(encoding="utf-8"))
        self.roles = {s["name"]: s["role"] for s in self.sets}
        self.paths = {s["name"]: s["paths"] for s in self.sets if s["role"] != "reference"}
        self.keys = {n: json.loads((self.dir / "keys" / f"{n}.json").read_text(encoding="utf-8")) for n in self.paths}
        self.names = json.loads((self.dir / "names_dictionary.json").read_text(encoding="utf-8"))
        self.context = json.loads((self.dir / "context.json").read_text(encoding="utf-8"))
        self.post_objects = self.context["post_objects"]
        self.counted = [n for n in self.paths
                        if self.roles[n] in COUNTED_ROLES or n in COUNTED_SETS_EXTRA]
        self.phase1_counted = [n for n in self.paths if self.roles[n] in COUNTED_ROLES]
        self.external = [n for n in self.paths if self.roles[n] == "external_baseline"]
        spec_path = self.dir / "sets.json"
        specs = json.loads(spec_path.read_text(encoding="utf-8"))["sets"] if spec_path.is_file() else []
        indexed = {s["name"] for s in self.sets}
        self.pending = [s["name"] for s in specs if s["name"] not in indexed and not is_ready(s)]
        self.ready_not_indexed = [s["name"] for s in specs if s["name"] not in indexed and is_ready(s)]
        co = self.dir / "post_cutoff_id_rows.json"
        co_data = json.loads(co.read_text(encoding="utf-8")) if co.is_file() else None
        self.cooccur = co_data["ids"] if co_data else None
        self.cooccur_stamp = co_data["stamp"] if co_data else None
        self.ids_to_names: dict[str, list[str]] = {}
        for low, e in self.names.items():
            for ref in e["refs"]:
                self.ids_to_names.setdefault(ref, []).append(low)

    def stamp(self) -> dict:
        return {n: [[f["path"], f["bytes"], f["modified"]] for s in self.sets if s["name"] == n for f in s["files"]]
                for n in self.paths}

    def stale_files(self) -> list[str]:
        """Indexed files that are missing or whose size or minute mtime changed since indexing."""
        out = [f"{n}: set is ready but not indexed" for n in self.ready_not_indexed]
        if self.cooccur_stamp is not None and self.cooccur_stamp != self.stamp():
            out.append("post_cutoff_id_rows.json: built on other set files; rebuild it (index cooccur)")
        for s in self.sets:
            if s["role"] == "reference":
                continue
            for f in s["files"]:
                p = f["path"]
                if not os.path.exists(p):
                    out.append(f"{s['name']}: missing {p}")
                    continue
                mod = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
                if os.path.getsize(p) != f["bytes"] or mod != f["modified"]:
                    out.append(f"{s['name']}: changed {p}")
        return out

    def name_kinds(self, low: str) -> set[str]:
        """Kinds of the objects a dictionary name refers to: group, campaign_pre, campaign_post,
        software, actor_other (misp threat-actor values)."""
        e = self.names.get(low)
        if not e:
            return set()
        out = set()
        for ref in e["refs"]:
            if ref.startswith("G"):
                out.add("group")
            elif ref.startswith("C"):
                out.add("campaign_post" if ref in self.post_objects else "campaign_pre")
            elif ref.startswith("S"):
                out.add("software")
            else:
                out.add("actor_other")
        return out


def content_rule_keys(keys: set[tuple[str, str]], content: dict, index: Index,
                      answer_groups: set[str]) -> tuple[set[tuple[str, str]], list[str]]:
    """Keys under the content-level rule (user decision 3, Track B).

    Without ``content_keys``: drops group IDs (the answer group's and any other),
    names that refer to a group, a misp threat actor or a
    campaign created before the cutoff, and names outside the dictionary. Keeps: CVE, GHSA,
    advisory, CAPEC, rule IDs and strings, campaign IDs, software IDs and names (software names count as
    content), names of campaigns created on or after the cutoff, and the item's ``content_keys``
    (``campaign_names`` of post-cutoff campaigns, ``software_ids``, ``software_names``, ``advisory``).
    Returns the keys and a list of dropped keys for the record.
    """
    out, dropped = set(), []
    if content:
        return _content_keys_contract(keys, content, index, answer_groups)
    answer_names = {n for g in answer_groups for n in index.ids_to_names.get(g, [])}
    for cls, key in keys:
        if cls == "attack_id":
            if key.startswith(("S", "C")):
                out.add((cls, key))
            else:
                dropped.append(f"{cls}:{key}")
            continue
        if cls == "names":
            kinds = index.name_kinds(key)
            if "software" in kinds and key not in answer_names or kinds == {"campaign_post"}:
                out.add((cls, key))
            else:
                dropped.append(f"{cls}:{key}")
            continue
        out.add((cls, key))
    for name in content.get("campaign_names") or []:
        low = term(name)
        if "campaign_post" in index.name_kinds(low):
            out.add(("names", low))
        else:
            dropped.append(f"content_keys.campaign_names:{low}")
    for sid in content.get("software_ids") or []:
        sid = str(sid).upper()
        if ATTACK_ID_FULL.fullmatch(sid) and sid.startswith("S"):
            out.add(("attack_id", sid))
            for low in index.ids_to_names.get(sid, []):
                if low not in answer_names:
                    out.add(("names", low))
    for name in content.get("software_names") or []:
        out.add(("names", term(name)))
    for adv in content.get("advisory") or []:
        out.add(canon("advisory", adv))
    return out, sorted(set(dropped))


REL_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def _content_keys_contract(keys: set[tuple[str, str]], content: dict, index: Index,
                           answer_groups: set[str]) -> tuple[set[tuple[str, str]], list[str]]:
    """Content rule when the row carries ``content_keys`` (orchestrator decision of Dec 10 for Track B).

    Drops ``answer_group_ids`` and ``answer_names`` (and every dictionary alias of those group IDs)
    from the subject keys. Keeps the other subject keys and adds ``campaign_ids``,
    ``campaign_names``, ``software_ids`` (with their dictionary names), ``software_names``,
    ``advisory`` and ``rel_ids`` (as rule UUIDs). ``sentence_sha1`` is checked by the sentence index.
    """
    groups = {str(g).upper() for g in content.get("answer_group_ids") or []} | set(answer_groups)
    drop_names = {term(n) for n in content.get("answer_names") or []}
    drop_names |= {n for g in groups for n in index.ids_to_names.get(g, [])}
    drop_names |= {g.lower() for g in groups}  # the group ID written as a name
    out, dropped = set(), []
    for cls, key in keys:
        if (cls == "attack_id" and key in groups) or (cls == "names" and key in drop_names):
            dropped.append(f"{cls}:{key}")
        else:
            out.add((cls, key))
    for cid in content.get("campaign_ids") or []:
        out.add(canon("attack_id", cid))
    for name in content.get("campaign_names") or []:
        out.add(("names", term(name)))
    for sid in content.get("software_ids") or []:
        sid = canon("attack_id", sid)
        out.add(sid)
        for low in index.ids_to_names.get(sid[1], []):
            if low not in drop_names:
                out.add(("names", low))
    for name in content.get("software_names") or []:
        if term(name) not in drop_names:
            out.add(("names", term(name)))
    for adv in content.get("advisory") or []:
        out.add(canon("advisory", adv))
    for rel in content.get("rel_ids") or []:
        m = REL_UUID_RE.search(str(rel))
        if m:
            out.add(("uuid", m.group(0).lower()))
    out = {k for k in out if k[1]}
    return out, sorted(set(dropped))


def expand_aliases(keys: set[tuple[str, str]], index: Index) -> set[tuple[str, str]]:
    """Strict rule: every G, C or S ID also stands for all of its dictionary names and aliases."""
    out = set(keys)
    for cls, key in keys:
        if cls == "attack_id":
            for low in index.ids_to_names.get(key, []):
                out.add(("names", low))
    return out


def run_join(rows: list[dict], index: Index, rule: str, cpus: int, out_dir: Path,
             scan_cache: Path | None = None, sentence_lookup=None) -> tuple[list[dict], dict]:
    """Subject check of normalised rows.

    Each row: ``id``, ``track``, ``task``, ``source``, ``keys`` (set of (class, key)), ``content``
    (content_keys dict), ``answer_groups`` (set of G IDs), ``sentence_keys`` (set of 16-hex sha1
    keys), ``error`` (str or None) and pass-through fields. Returns per-row results and run stats.
    """
    t0 = time.time()
    for r in rows:
        r["_phase1_keys"] = set(r["keys"])
        if rule == "content":
            r["_gate_keys"], r["_dropped"] = content_rule_keys(r["keys"], r.get("content") or {}, index,
                                                               r.get("answer_groups") or set())
        else:
            r["_gate_keys"], r["_dropped"] = expand_aliases(r["keys"], index), []

    needed = sorted({k for r in rows for cls, k in (r["_phase1_keys"] | r["_gate_keys"])
                     if cls == "strings" or (cls == "names" and k not in index.names)} - {""})
    cache = {}
    for p in [scan_cache, out_dir / "scan_cache.json"]:
        if p and p.is_file():
            c = json.loads(p.read_text(encoding="utf-8"))
            if c.get("stamp") == index.stamp():
                cache.update(c["terms"])
    missing = [t for t in needed if t not in cache]
    scan_seconds = 0.0
    if missing:
        t1 = time.time()
        found = scan_terms(index.paths, missing, cpus)
        scan_seconds = round(time.time() - t1, 1)
        for t in missing:
            cache[t] = {n: found[n][t] for n in index.paths if t in found[n]}
    (out_dir / "scan_cache.json").write_text(
        json.dumps({"stamp": index.stamp(), "terms": {t: cache[t] for t in needed}}, ensure_ascii=False),
        encoding="utf-8")

    def lookup(setname, cls, key):
        """(rows that hold the key, whether the key is an ambiguous name)."""
        idx = index.keys[setname]
        if cls == "names":
            if key in index.names:
                if index.names[key]["ambiguous"]:
                    e = idx["names_ambiguous"].get(key)
                    return (e["rows_case_sensitive"] if e else 0), True
                e = idx["names"].get(key)
                return (e["rows"] if e else 0), False
            return cache[key].get(setname, 0), len(key) < 4
        if cls == "strings":
            return cache[key].get(setname, 0), len(key) < 4
        return idx[cls].get(key, 0), False

    def hits_of(keys):
        hits: dict[str, dict[str, list]] = {}
        content_sets, name_sets, amb_sets = set(), set(), set()
        for cls, key in sorted(keys):
            for setname in index.paths:
                n, ambiguous = lookup(setname, cls, key)
                if not n:
                    continue
                label = "names_ambiguous" if ambiguous else cls
                hits.setdefault(setname, {}).setdefault(label, []).append([key, n])
                if ambiguous:
                    amb_sets.add(setname)
                elif cls == "names":
                    name_sets.add(setname)
                else:
                    content_sets.add(setname)
        return hits, content_sets, name_sets, amb_sets

    counted = set(index.counted)
    p1_counted = set(index.phase1_counted)
    results = []
    for r in rows:
        base = {"item_id": r["id"], "track": r.get("track"), "task": r.get("task"), "source": r.get("source"),
                "rule": rule}
        if r.get("error"):
            results.append({**base, "pass": False,
                            "reasons": [{"check": "input", "reason": r["error"]}]})
            continue
        # Phase 1 columns, computed exactly as subject_check.py did (keys as given).
        _p1_hits, c1, n1, a1 = hits_of(r["_phase1_keys"])
        bad1 = c1 | n1
        no_keys = not r["_phase1_keys"]
        has_content = any(cls != "names" for cls, _ in r["_phase1_keys"])
        survivor = not no_keys and not bad1 & p1_counted
        phase1 = {
            "no_subject_keys": no_keys, "no_content_keys": not has_content, "survivor": survivor,
            "survivor_strict": survivor and not a1 & p1_counted,
            "survivor_content_only": has_content and not c1 & p1_counted,
            "survivor_incl_external": survivor and not bad1 & set(index.external),
            "survivor_and_not_in_train_dev": survivor and "frozen_train_dev" not in bad1,
            "key_hit_frozen_train_dev": "frozen_train_dev" in bad1,
            "key_hit_frozen_test": "frozen_test" in bad1,
        }
        # Gate decision. Under the content rule a bare C or S ID of an object created on or after
        # the cutoff counts only in rows that also hold the object's name or alias, or one of the
        # item's own sentences (orchestrator decision of Dec 10, after Track B read the contexts).
        reasons = []
        gate_keys = r["_gate_keys"]
        if rule == "content":
            bare = {(c, k) for c, k in gate_keys
                    if c == "attack_id" and k[:1] in ("C", "S") and k in index.post_objects}
            gate_keys = gate_keys - bare
            for _c, key in sorted(bare):
                if index.cooccur is None:
                    reasons.append({"check": "subject", "reason": "cooccur_index_missing", "counted": True})
                    break
                sk = r.get("sentence_keys") or set()
                per_set: dict[str, list[int]] = {}
                for e in index.cooccur.get(key, []):
                    with_ctx = e["has_name"] or bool(sk & set(e["sentence_keys"]))
                    per_set.setdefault(e["set"], [0, 0])[0 if with_ctx else 1] += 1
                for setname, (n_ctx, n_bare) in sorted(per_set.items()):
                    if setname not in index.paths:
                        continue
                    if n_ctx:
                        reasons.append({"check": "subject", "set": setname, "role": index.roles[setname],
                                        "class": "attack_id_with_name_or_sentence", "key": key, "rows": n_ctx,
                                        "counted": setname in counted})
                    if n_bare:
                        reasons.append({"check": "subject", "set": setname, "role": index.roles[setname],
                                        "class": "attack_id_bare", "key": key, "rows": n_bare,
                                        "counted": False})
        g_hits, cg, ng, ag = hits_of(gate_keys)
        if not r["_gate_keys"] and not r.get("sentence_keys"):
            reasons.append({"check": "subject", "reason": "no_subject_keys_under_rule", "counted": True})
        for setname in sorted(g_hits):
            for label, pairs in sorted(g_hits[setname].items()):
                for key, n in pairs:
                    reasons.append({"check": "subject", "set": setname, "role": index.roles[setname],
                                    "class": label, "key": key, "rows": n,
                                    "counted": setname in counted})
        sent_hits = sentence_lookup(r.get("sentence_keys") or set()) if sentence_lookup else {}
        for setname, keys_hit in sorted(sent_hits.items()):
            if setname == "_error":
                reasons.append({"check": "subject_sentence", "reason": keys_hit, "counted": True})
                continue
            for key in sorted(keys_hit):
                reasons.append({"check": "subject_sentence", "set": setname, "role": index.roles.get(setname, ""),
                                "class": "sentence_sha1", "key": key, "rows": None,
                                "counted": setname in counted})
        passed = not any(x["counted"] for x in reasons)
        results.append({**base, "pass": passed, "reasons": reasons,
                        "keys_checked": sorted(f"{c}:{k}" for c, k in r["_gate_keys"]),
                        "keys_dropped_by_rule": r["_dropped"],
                        "sentence_keys_checked": len(r.get("sentence_keys") or ()),
                        "phase1": phase1, "hit_sets": sorted((cg | ng | ag) & counted),
                        "declared_in_frozen_split": r.get("in_frozen_split", "none")})
    stats = {"scanned_terms": len(missing), "cached_terms": len(needed) - len(missing),
             "scan_seconds": scan_seconds, "join_seconds": round(time.time() - t0, 1)}
    return results, stats


def reason_label(reason: dict) -> str:
    """Short label for the drops-by-reason tables: check:class@set, or check:reason."""
    if "set" in reason:
        return f"{reason['check']}:{reason.get('class') or reason.get('kind')}@{reason['set']}"
    return f"{reason['check']}:{reason.get('reason', '')}"


# ---------------------------------------------------------------------------
# Rows that hold a bare post-cutoff campaign or software ID (content rule)

_CO: dict = {}


def _init_cooccur(ids: list[str], id_names: dict[str, list[str]]) -> None:
    _CO.update(ids=set(ids), id_names=id_names,
               rx=re.compile(rb"(?:" + b"|".join(i.encode() for i in sorted(ids)) + rb")"),
               matcher=TermMatcher(sorted({n for v in id_names.values() for n in v})))


def _cooccur_chunk(job):
    from cybercti.benchgate.sentences import row_keys

    setname, path, start, end = job
    out = []
    for offset, line in iter_range(path, start, end, with_offset=True):
        if not _CO["rx"].search(line):
            continue
        row = json.loads(line)
        text = row_text(row)
        found = {a for a in ATTACK_ID_RE.findall(text) if a in _CO["ids"]}
        if not found:
            continue
        low = lower_same_length(text)
        names = set(_CO["matcher"].find(low))
        if "](" in low or "(citation:" in low:
            names |= set(_CO["matcher"].find(clean_attack_text(low)))
        keys = sorted(row_keys(row))
        rid = str(row.get("id") or "") if isinstance(row, dict) else ""
        for i in sorted(found):
            hit_names = sorted(names & set(_CO["id_names"].get(i, [])))
            out.append((i, {"set": setname, "path": path, "byte_offset": offset, "row_id": rid,
                            "has_name": bool(hit_names), "names_found": hit_names, "sentence_keys": keys}))
    return out


def build_cooccur(index_dir: str | Path, cpus: int) -> dict:
    """Write ``post_cutoff_id_rows.json``: per C or S ID created on or after the cutoff, every row of an
    indexed set that holds the bare ID, with whether the row also names the object and its sentence keys."""
    index = Index(index_dir)
    ids = sorted(i for i in index.post_objects if i[:1] in ("C", "S"))
    id_names = {i: list(index.ids_to_names.get(i, [])) for i in ids}
    jobs = [(name, p, a, b) for name, paths in index.paths.items() for p, a, b in chunk_ranges(paths)]
    jobs.sort(key=lambda j: j[3] - j[2], reverse=True)
    res: dict[str, list] = {i: [] for i in ids}
    with Pool(cpus, initializer=_init_cooccur, initargs=(ids, id_names)) as pool:
        for part in pool.imap_unordered(_cooccur_chunk, jobs):
            for i, e in part:
                res[i].append(e)
    for v in res.values():
        v.sort(key=lambda e: (e["set"], e["path"], e["byte_offset"]))
    data = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "stamp": index.stamp(), "ids": res,
            "id_names": id_names,
            "note": "names are every dictionary name and alias of the object, ambiguous ones included"}
    out = Path(index_dir) / "post_cutoff_id_rows.json"
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {i: {"rows": len(v), "rows_with_name": sum(e["has_name"] for e in v)} for i, v in res.items() if v}
