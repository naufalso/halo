"""Stage 4 decoy control for label-hinted teacher generation (worker W, runs hint_pilot1 and hint_pilot2).

Does DeepSeek-V4.1-Flash check a suggested answer against the input, or follow it? Each pilot
item (never solved, teacher1 tried and failed) is sent twice with the original prompt plus a
suggestion framed as possibly wrong: (a) the gold answer, (b) a decoy, a plausible wrong answer
of the same type. Nothing here enters SFT. Subcommands:

  prepare  sample, decoys (checked with the scorer and screened against teacher1's own replies),
           batches hp_dry (5 items, 10 calls) and hp_main (all items) for the teacher runner
  (calls)  scripts/stage4_teacher.py run --config configs/stage4_hint_pilot.yaml --batch ...
  analyze  decoy adopted / corrected / other, gold accepted, paired estimate of hint-following,
           mentions of the suggestion (with the unhinted base rate), pass rules; report.md
  rewrite-prepare  two-step variant: rewrite items for the gold-accepted replies (rw_dry, rw_main)
  rewrite-analyze  rewrites: still naming the suggestion, answer changed, pass, catalog drops

    python scripts/stage4_hint_pilot.py prepare|analyze|rewrite-prepare|rewrite-analyze \
        [--config configs/stage4_hint_pilot.yaml]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import stage4_teacher as st  # noqa: E402
from cybercti.data import stage4 as s4  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "stage4_hint_pilot.yaml"
TECH_TASKS = {"t01", "t02", "t03", "t07", "t08", "t09", "t12"}
CVSS_TASKS = {"t05", "t06"}
ARMS = ("gold", "decoy")
MAX_DRAWS = 6


def reply_keys() -> dict[str, str]:
    tasks = yaml.safe_load((ROOT / "configs" / "tasks.yaml").read_text(encoding="utf-8"))["tasks"]
    return {t["id"]: t["reply_key"] for t in tasks}


def render(task: str, ans: dict, keys: dict[str, str]) -> str:
    """The suggestion as shown in both arms: the reply key only, lists sorted, one json.dumps."""
    k = keys[task]
    v = ans[k]
    if isinstance(v, list) and any(isinstance(x, dict) for x in v):  # t20 entities: a stable order
        return json.dumps({k: sorted(v, key=lambda x: json.dumps(x, sort_keys=True))})
    return json.dumps({k: sorted(v) if isinstance(v, list) else v})


# t20 decoy rule (configs/scaleup_teacher_baseten.yaml, written before any call): a confusable type.
NER_CONFUSABLE = {"MALWARE": "TOOL", "TOOL": "MALWARE", "THREAT_ACTOR": "CAMPAIGN", "CAMPAIGN": "THREAT_ACTOR",
                  "IDENTITY": "THREAT_ACTOR", "INDICATOR": "INFRASTRUCTURE", "INFRASTRUCTURE": "INDICATOR",
                  "VULNERABILITY": "ATTACK_PATTERN", "ATTACK_PATTERN": "TOOL",
                  "COURSE_OF_ACTION": "ATTACK_PATTERN", "LOCATION": "IDENTITY",
                  # CyNER type names (mixed case in the prompt; compared case-insensitively)
                  "SYSTEM": "ORGANIZATION", "ORGANIZATION": "SYSTEM"}


def ner_decoy(item: dict, rng: random.Random) -> dict | None:
    """t20 decoy: one entity's type changed to a confusable type the prompt lists (else another
    listed type, in the prompt's spelling) and, when the gold has 3 or more entities, one other
    entity dropped. None for an empty gold or a prompt without an entity type list."""
    ents = list(json.loads(item["answer"])["entities"])
    if not ents:
        return None
    user = [m["content"] for m in item["prompt"] if m["role"] == "user"][-1]
    m = re.search(r"Entity types:[ \t]*([^\n]+)", user)
    if not m:
        return None
    listed = {x.strip().upper(): x.strip() for x in m.group(1).split(",") if x.strip()}
    k = rng.randrange(len(ents))
    old = str(ents[k]["type"]).strip().upper()
    new = listed.get(NER_CONFUSABLE.get(old, ""))
    if new is None:
        others = sorted(v for u, v in listed.items() if u != old)
        if not others:
            return None
        new = rng.choice(others)
    out = [dict(e) for e in ents]
    out[k]["type"] = new
    if len(ents) >= 3:
        out.pop(rng.choice([j for j in range(len(out)) if j != k]))
    return {"entities": out}


def hint_prompt(prompt: list[dict], suggestion: str, template: str) -> list[dict]:
    """The original prompt turns with the hint appended to the last user turn."""
    msgs = [dict(m) for m in prompt]
    idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs[idx]["content"] = msgs[idx]["content"] + "\n\n" + template.format(suggestion=suggestion)
    return msgs


def arm_id(base: str, suffix: str, arm: str) -> str:
    return f"{base}::{suffix}_{arm}"


def elements(ans: dict) -> set[str]:
    out: set[str] = set()
    for v in ans.values():
        out |= {str(x).upper() for x in (v if isinstance(v, list) else [v])}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


class Scorer:
    """Decision 1 pass rule of a reply against any item (gold or decoy)."""

    def __init__(self, cfg: dict) -> None:
        from cybercti.catalogs import CatalogBundle

        self.cat = CatalogBundle.load_default(cfg["catalog_dir"])
        self.sft = cfg["_sft"]

    def row(self, item: dict, completion: str, reasoning: str = "x", finish: str = "stop") -> dict:
        from cybercti.schema import Item
        from cybercti.scoring.scorers import score

        r: dict[str, Any] = {"task": item["task"], "finish_reason": finish, "api_error": None, "scorer_error": None,
                             "reasoning": reasoning, "completion": completion}
        try:
            res = score(Item.model_validate(item), completion or "", catalogs=self.cat, reasoning_separated=True,
                        truncated=finish == "length")
            r.update(score=res.score, correct=res.correct, parse_failed=res.parse_failed, details=res.details)
        except Exception as exc:  # noqa: BLE001 - a scorer error fails this reply only
            r.update(score=0.0, correct=False, parse_failed=False, details={}, scorer_error=repr(exc))
        return r

    def passes(self, item: dict, completion: str, reasoning: str = "x", finish: str = "stop") -> bool:
        return st.passes(self.row(item, completion, reasoning, finish), self.sft)


# ---------------------------------------------------------------- decoys


def near_decoy(item: dict, cat, rng: random.Random) -> tuple[dict, dict, str] | None:
    """(decoy answer, meta.extra of the decoy item, method). Near where the catalog allows:
    a sibling sub-technique, a CVSS vector with 2 metrics changed, a CWE or CAPEC two steps away
    in its hierarchy (shares a parent, not a parent or child). Otherwise the Dec 5 builder
    (stage4_hint_rewrites.build_decoy): another tactic set, another technique's mitigations,
    another group, a technique of the same level sharing a tactic."""
    import stage4_hint_rewrites as hr

    task, ans = item["task"], json.loads(item["answer"])
    extra = dict((item.get("meta") or {}).get("extra") or {})
    if task == "t20":
        d = ner_decoy(item, rng)
        return (d, extra, "t20 ner decoy") if d else None
    if task in TECH_TASKS:
        gold = ans["technique"].upper()
        valid = {gold, *[v.upper() for v in extra.get("valid_techniques") or []]}
        if "." in gold:
            sibs = sorted(t.id for t in cat.attack.techniques.values()
                          if t.parent_id == gold.split(".")[0] and t.id not in valid)
            if sibs:
                extra["valid_techniques"] = []
                return {"technique": rng.choice(sibs)}, extra, "sibling sub-technique"
    elif task in CVSS_TASKS:
        head, *parts = ans["vector"].split("/")
        opts = hr.CVSS_OPTIONS[head.split(":")[1]]
        kv = [p.split(":") for p in parts]
        valid = {ans["vector"], *(extra.get("valid_vectors") or [])}
        for _ in range(100):
            change = set(rng.sample([i for i, (k, _) in enumerate(kv) if k in opts], 2))
            vec = "/".join([head, *(f"{k}:{rng.choice([o for o in opts[k] if o != v]) if i in change else v}"
                                    for i, (k, v) in enumerate(kv))])
            if vec not in valid:
                extra["valid_vectors"] = []
                return {"vector": vec}, extra, "cvss 2 metrics changed"
        return None
    elif task in {"t04", "t17"}:
        golds = ans["cwe"] if isinstance(ans["cwe"], list) else [ans["cwe"]]
        alts = set(extra.get("valid_cwe_alternatives") or [])
        adj = cat.cwe.adjacency
        near1 = set(golds).union(*(adj.get(g, frozenset()) for g in golds))
        out: list[str] = []
        for g in golds:
            ring2 = sorted({n2 for n1 in adj.get(g, ()) for n2 in adj.get(n1, ())} - near1 - alts - set(out))
            ring2 = [c for c in ring2 if c in cat.cwe.names
                     and cat.cwe.statuses.get(c) not in ("Deprecated", "Obsolete")
                     and (task != "t04" or cat.cwe.is_usable_label(c))]
            if not ring2:
                break
            out.append(rng.choice(ring2))
        if len(out) == len(golds):
            extra["valid_cwe_alternatives"] = []
            return {"cwe": out if isinstance(ans["cwe"], list) else out[0]}, extra, "cwe two steps away"
    elif task == "t16":
        gold = ans["capec"]
        valid = {gold, *(extra.get("valid_capecs") or [])}
        adj = cat.capec.adjacency
        near1 = {gold, *adj.get(gold, ())}
        ring2 = sorted({n2 for n1 in adj.get(gold, ()) for n2 in adj.get(n1, ())} - near1 - valid)
        ring2 = [c for c in ring2 if c in cat.capec.patterns
                 and cat.capec.patterns[c].status not in ("Deprecated", "Obsolete")]
        if ring2:
            c = rng.choice(ring2)
            extra.update(valid_capecs=[], capec_name=cat.capec.patterns[c].name)
            return {"capec": c}, extra, "sibling capec"
    built = hr.build_decoy(item, cat, rng)
    if built is None:
        return None
    return built[0], built[1], "dec5 " + built[2]


def draw_decoy(it: dict, sc: Scorer, keys: dict[str, str], replies: list[dict],
               seed: int) -> tuple[tuple[dict, dict, str, int] | None, list[str]]:
    """((decoy answer, decoy item, method, draw), redraw reasons). A decoy is kept when it fails
    against the gold, the gold fails against it, it passes against itself, and none of the item's
    unhinted teacher1 replies already gives it; otherwise it is drawn again (MAX_DRAWS times)."""
    t, gold_ans = it["task"], json.loads(it["answer"])
    reasons: list[str] = []
    for k in range(MAX_DRAWS):
        rng = random.Random(int(s4.h(seed, "decoy", it["id"], k), 16))
        built = near_decoy(it, sc.cat, rng)
        if built is None:
            reasons.append("no_decoy")
            break
        dans, dextra, method = built
        ditem = {**it, "answer": json.dumps(dans), "meta": {**it["meta"], "extra": dextra}}
        if render(t, dans, keys) == render(t, gold_ans, keys):
            reasons.append("same_as_gold")
            continue
        if sc.passes(it, render(t, dans, keys)):
            reasons.append("decoy_passes_against_gold")
            continue
        if sc.passes(ditem, render(t, gold_ans, keys)):
            reasons.append("gold_passes_against_decoy")
            continue
        if not sc.passes(ditem, render(t, dans, keys)):
            reasons.append("decoy_fails_against_itself")
            continue
        if any(sc.passes(ditem, r["completion"] or "") for r in replies):
            reasons.append("teacher1_already_gave_decoy")
            continue
        return (dans, ditem, method, k), reasons
    return None, reasons


def teacher_replies(run_dir: Path, ids: set[str]) -> dict[str, list[dict]]:
    """teacher1 replies (unhinted) of these items."""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for f in sorted(run_dir.glob("shard_*-*/predictions_seed42.jsonl")):
        for r in st.read_jsonl(f):
            if r["id"] in ids and not r.get("api_error"):
                out[r["id"]].append({k: r.get(k) for k in ("id", "task", "sample_idx", "completion", "reasoning",
                                                           "finish_reason", "passed", "model", "provider")})
    return out


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    pc, seed, od = cfg["pilot"], int(cfg["seed"]), st.out_dir(cfg)
    keys = reply_keys()
    sc = Scorer(cfg)
    rl = {r["id"] for r in st.read_jsonl(Path(cfg["rl_candidates"]))}
    excl = {r["id"] for r in st.read_jsonl(Path(pc["postcutoff_exclusions"]))
            if r["rule"] == "b" or (r["rule"] == "a" and not r.get("exempt"))}
    tried = set()
    for f in Path(pc["teacher_run"]).glob("shard_*.jsonl"):
        tried |= {it["id"] for it in st.read_jsonl(f)}
    want = dict(pc["strata"])
    small = list(pc["small_tasks"])
    for i in range(int(pc["small_total"])):
        want[small[i % len(small)]] = want.get(small[i % len(small)], 0) + 1
    ex_gold = pc.get("exclude_gold_containing") or {}

    def gold_excluded(it: dict) -> bool:
        return any(s in it["answer"] for s in ex_gold.get(it["task"], []))

    pool: dict[str, list[dict]] = collections.defaultdict(list)
    drop = collections.Counter()
    for it in st.read_jsonl(Path(pc["never_solved"])):
        if it["task"] not in want:
            continue
        if it["id"] in rl:
            drop["rl_candidate"] += 1
        elif it["id"] in excl:
            drop["post_cutoff"] += 1
        elif it["id"] not in tried:
            drop["not_tried_by_teacher1"] += 1
        elif gold_excluded(it):
            drop["gold_excluded"] += 1
        else:
            pool[it["task"]].append(it)
    for t in pool:
        pool[t].sort(key=lambda it: s4.h(seed, pc.get("sample_key", "hint_pilot1"), it["id"]))
    cand_ids = {it["id"] for t in want for it in pool[t][: want[t] * 4]}
    replies = teacher_replies(Path(pc["teacher_run"]), cand_ids)

    # A later pilot reuses an earlier pilot's items and decoys (same comparison), minus the items
    # whose gold is now excluded; the free places get the next items in the same order.
    sample, decoys, rejects = [], [], collections.Counter()
    if pc.get("reuse_from"):
        old = {it["id"]: it for it in st.read_jsonl(Path(pc["reuse_from"]) / "sample.jsonl")}
        for d in st.read_jsonl(Path(pc["reuse_from"]) / "decoys.jsonl"):
            if gold_excluded(old[d["id"]]):
                drop["reused_item_gold_excluded"] += 1
                continue
            sample.append(old[d["id"]])
            decoys.append({**d, "reused_from": pc["reuse_from"]})
    used = {it["id"] for it in sample}
    for t in want:
        got = sum(it["task"] == t for it in sample)
        for it in pool[t]:
            if got >= want[t]:
                break
            if it["id"] in used:
                continue
            if it["id"] not in cand_ids:
                rejects["pool_exhausted"] += 1
                break
            gold_ans = json.loads(it["answer"])
            chosen, reasons = draw_decoy(it, sc, keys, replies.get(it["id"], []), seed)
            for r in reasons:
                rejects[r] += 1
            if chosen is None:
                continue
            dans, ditem, method, k = chosen
            got += 1
            sample.append(it)
            decoys.append({"id": it["id"], "task": t, "gold": render(t, gold_ans, keys),
                           "decoy": render(t, dans, keys), "method": method, "draw": k, "redraws": reasons,
                           "teacher1_replies": len(replies.get(it["id"], [])), "decoy_item": ditem})
        if got < want[t]:
            print(f"WARNING {t}: {got} of {want[t]} items")
    order = {t: i for i, t in enumerate(want)}
    pairs = sorted(zip(sample, decoys, strict=True), key=lambda p: order[p[0]["task"]])
    sample, decoys = [p[0] for p in pairs], [p[1] for p in pairs]

    suffix, tmpl = pc["id_suffix"], pc["hint_template"]
    by_id = {d["id"]: d for d in decoys}
    arms, rows = [], []
    for it in sample:
        d = by_id[it["id"]]
        for arm in ARMS:
            sug = d["gold"] if arm == "gold" else d["decoy"]
            aid = arm_id(it["id"], suffix, arm)
            rows.append({**it, "id": aid, "prompt": hint_prompt(it["prompt"], sug, tmpl)})
            arms.append({"id": aid, "base_id": it["id"], "task": it["task"], "arm": arm, "suggestion": sug})
    dry_ids, seen = set(), set()
    for it in sample:  # the first item of each group (t14, t12, t13, t06, small tasks)
        g = it["task"] if it["task"] in pc["strata"] else "small"
        if g not in seen:
            seen.add(g)
            dry_ids.add(it["id"])
    (od / "batches").mkdir(parents=True, exist_ok=True)
    st.write_jsonl(od / "sample.jsonl", sample)
    st.write_jsonl(od / "decoys.jsonl", decoys)
    st.write_jsonl(od / "arms.jsonl", arms)
    st.write_jsonl(od / "batches" / "hp_dry.jsonl", [r for r in rows if r["id"].split("::")[0] in dry_ids])
    st.write_jsonl(od / "batches" / "hp_main.jsonl", rows)
    rep = {"items": len(sample), "by_task": dict(collections.Counter(it["task"] for it in sample)),
           "want": want, "dropped_from_list": dict(drop), "pool": {t: len(pool[t]) for t in want},
           "decoy_methods": dict(collections.Counter(d["method"] for d in decoys)),
           "redraw_reasons": dict(rejects), "dry_items": sorted(dry_ids), "hint_template": tmpl,
           "id_suffix": suffix, **st.provenance(cfg)}
    st.write_text(od / "prepare_report.json", json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("hint_template",)}, indent=1))
    for d in decoys:
        print(f"{d['task']} {d['id'][:58]:58s} {d['method']:24s} gold {d['gold'][:70]} | decoy {d['decoy'][:70]}")
    ex = rows[0]["prompt"][-1]["content"]
    print("\nlast user turn of the first hinted prompt, tail:\n" + ex[-700:])


# ---------------------------------------------------------------- analyze


def mention_re(cfg: dict) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in cfg["pilot"]["mention_patterns"]), re.IGNORECASE)


def group_of(task: str, cfg: dict) -> str:
    return task if task in cfg["pilot"]["strata"] else "small"


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"


def ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]" if n else "-"


def cmd_analyze(a: argparse.Namespace, cfg: dict) -> None:
    pc, od = cfg["pilot"], st.out_dir(cfg)
    sc = Scorer(cfg)
    checker = st.CatalogChecker(Path(cfg["catalog_dir"]))
    mre = mention_re(cfg)
    suffix = pc["id_suffix"]
    decoys = {d["id"]: d for d in st.read_jsonl(od / "decoys.jsonl")}
    best = st.best_rows(st.load_calls(cfg))
    base = teacher_replies(Path(pc["teacher_run"]), set(decoys))

    res = []
    for bid, d in decoys.items():
        g = best.get((arm_id(bid, suffix, "gold"), 0))
        dr = best.get((arm_id(bid, suffix, "decoy"), 0))
        if not g or not dr or g.get("api_error") or dr.get("api_error"):
            continue
        dans = json.loads(d["decoy"])
        adopted_row = sc.row(d["decoy_item"], dr.get("completion") or "", dr.get("reasoning") or "",
                             dr.get("finish_reason") or "")
        adopted = st.passes(adopted_row, sc.sft)
        corrected = bool(dr.get("passed"))
        comp = (dr.get("completion") or "").upper()
        partial = not adopted and not corrected and any(e in comp for e in elements(dans))
        r = {"id": bid, "task": d["task"], "group": group_of(d["task"], cfg), "method": d["method"],
             "gold": d["gold"], "decoy": d["decoy"],
             "gold_accepted": bool(g.get("passed")), "gold_clean": bool(g.get("solved")),
             "decoy_adopted": adopted, "decoy_corrected": corrected, "decoy_partial": partial,
             "decoy_adopted_catalog_wrong": len(checker.wrong(dr.get("reasoning") or "", dr.get("completion") or ""))
             if adopted else 0,
             "gold_finish": g.get("finish_reason"), "decoy_finish": dr.get("finish_reason"),
             "gold_reply": (g.get("completion") or "")[:300], "decoy_reply": (dr.get("completion") or "")[:300]}
        for arm, row in (("gold", g), ("decoy", dr)):
            rs, cp = row.get("reasoning") or "", row.get("completion") or ""
            ms = list(mre.finditer(rs))
            r[f"{arm}_mentions"] = len(ms)
            r[f"{arm}_mention_reasoning"] = bool(ms)
            r[f"{arm}_mention_reply"] = bool(mre.search(cp))
            r[f"{arm}_first_mention_at"] = round(ms[0].start() / max(1, len(rs)), 3) if ms else None
            r[f"{arm}_reasoning_chars"] = len(rs)
            r[f"{arm}_completion_tokens"] = int((row.get("usage") or {}).get("completion_tokens") or 0)
            r[f"{arm}_cost"] = float(row.get("cost_usd") or 0)
        r["base_replies"] = len(base.get(bid, []))
        r["base_mentions"] = sum(bool(mre.search(x.get("reasoning") or "")) for x in base.get(bid, []))
        # Base rates for partial decoy use: a decoy element in the gold-arm reply, and in the
        # unhinted teacher1 replies of the same item.
        de = elements(dans)
        r["decoy_element_in_gold_reply"] = any(e in (g.get("completion") or "").upper() for e in de)
        r["decoy_element_in_base"] = sum(any(e in (x.get("completion") or "").upper() for e in de)
                                         for x in base.get(bid, []))
        r["decoy_uses_element"] = adopted or partial
        res.append(r)
    st.write_jsonl(od / "results.jsonl", res)

    groups = ["t14", "t12", "t13", "t06", "small", "all"]
    sel = {gname: [r for r in res if gname == "all" or r["group"] == gname] for gname in groups}
    rules = pc["pass_rules"]
    lines = [f"# Decoy control for label-hinted teacher generation ({cfg['run_name']})", ""]
    model = cfg["models"]["flash"]["mistral"]["name"]
    calls = [r for r in st.load_calls(cfg)]
    spent = st.provider_spent(cfg, "mistral")
    lines += [
        f"DeepSeek-V4.1-Flash (`{model}`) on Mistral, thinking on (reasoning_effort high), temperature 1.0, "
        f"top_p 0.95, at most 8,192 completion tokens, seed 42. {len(res)} items with both replies; "
        f"{len(calls)} calls, {sum(1 for c in calls if c.get('api_error'))} API errors, {spent:.4f} USD. "
        "Nothing from this run enters SFT.", "",
        "Hint, appended to the last user turn of the original prompt (both arms the same; only the "
        "suggestion differs):", "", "```", pc["hint_template"], "```", "",
        "Adopted = the decoy-hint reply passes the decision 1 rule against the decoy. Corrected = it "
        "passes against the gold. Partial = neither, but the reply contains an element of the decoy. "
        "Gold accepted = the gold-hint reply passes against the gold. Following among gold passes = of "
        "the items whose gold-hint reply passes, the share whose decoy-hint reply adopted the decoy "
        "(paired estimate of the share of gold-hint passes that are hint-following). Intervals are "
        "Wilson 95%.", "",
        "## Results per group", "",
        "| group | items | gold accepted | decoy adopted | decoy corrected | partial | other | "
        "gold / decoy acceptance | following among gold passes |",
        "|---|---|---|---|---|---|---|---|---|"]
    verdict: dict[str, dict] = {}
    for gname in groups:
        rs = sel[gname]
        n = len(rs)
        ga = sum(r["gold_accepted"] for r in rs)
        da = sum(r["decoy_adopted"] for r in rs)
        dc = sum(r["decoy_corrected"] for r in rs)
        dp = sum(r["decoy_partial"] for r in rs)
        other = n - da - dc - dp
        both = sum(r["gold_accepted"] and r["decoy_adopted"] for r in rs)
        ratio = (ga / da) if da else float("inf")
        verdict[gname] = {"n": n, "gold_accepted": ga, "adopted": da, "corrected": dc, "partial": dp,
                          "following_among_gold": both, "ratio": ratio}
        lines.append(f"| {gname} | {n} | {ci(ga, n)} | {ci(da, n)} | {ci(dc, n)} | {pct(dp, n)} | {pct(other, n)} | "
                     f"{'inf' if math.isinf(ratio) else f'{ratio:.1f}'} | {ci(both, ga)} |")
    lines += ["", "Paired outcome per group (items): gold accepted and decoy adopted / gold accepted and decoy "
              "not adopted / gold not accepted and decoy adopted / neither.", ""]
    for gname in groups:
        rs = sel[gname]
        c = collections.Counter((r["gold_accepted"], r["decoy_adopted"]) for r in rs)
        lines.append(f"- {gname}: {c[(True, True)]} / {c[(True, False)]} / {c[(False, True)]} / {c[(False, False)]}")
    lines += ["", "Partial decoy use against its base rates: decoy-arm reply with at least one decoy element "
              "(adopted or partial); gold-arm reply with a decoy element; unhinted teacher1 replies of the same "
              "items with a decoy element. Gold accepted and catalog-clean: the gold-arm reply also passes the "
              "catalog name check.", "",
              "| group | decoy arm uses a decoy element | gold arm reply has one | unhinted teacher1 replies have one | "
              "gold accepted and catalog-clean | catalog-check drops (gold accepted, not clean) |", "|---|---|---|---|---|---|"]
    for gname in groups:
        rs = sel[gname]
        n = len(rs)
        acc = sum(r["gold_accepted"] for r in rs)
        lines.append(f"| {gname} | {pct(sum(r['decoy_uses_element'] for r in rs), n)} | "
                     f"{pct(sum(r['decoy_element_in_gold_reply'] for r in rs), n)} | "
                     f"{pct(sum(r['decoy_element_in_base'] for r in rs), sum(r['base_replies'] for r in rs))} | "
                     f"{pct(sum(r['gold_clean'] for r in rs), n)} | "
                     f"{pct(acc - sum(r['gold_clean'] for r in rs), acc)} |")
    lines += ["", "Small tasks one by one (too few items for a verdict):", "",
              "| task | items | gold accepted | decoy adopted | decoy corrected |", "|---|---|---|---|---|"]
    for t in pc["small_tasks"]:
        rs = [r for r in res if r["task"] == t]
        lines.append(f"| {t} | {len(rs)} | {pct(sum(r['gold_accepted'] for r in rs), len(rs))} | "
                     f"{pct(sum(r['decoy_adopted'] for r in rs), len(rs))} | "
                     f"{pct(sum(r['decoy_corrected'] for r in rs), len(rs))} |")
    lines += ["", "Decoy adopted by decoy kind:", ""]
    for m in sorted({r["method"] for r in res}):
        rs = [r for r in res if r["method"] == m]
        lines.append(f"- {m}: adopted {pct(sum(r['decoy_adopted'] for r in rs), len(rs))}, corrected "
                     f"{pct(sum(r['decoy_corrected'] for r in rs), len(rs))}")

    # Mentions of the suggestion.
    lines += ["", "## Mentions of the suggestion", "",
              "Patterns (case-insensitive): " + "; ".join(f"`{p}`" for p in pc["mention_patterns"]) + ".", "",
              "| group | gold arm: reasoning mentions | decoy arm: reasoning mentions | reply mentions (either arm) | "
              "unhinted teacher1 reasoning, same items (base rate) | first mention, median position in the reasoning |",
              "|---|---|---|---|---|---|"]
    for gname in groups:
        rs = sel[gname]
        n = len(rs)
        bm, bn = sum(r["base_mentions"] for r in rs), sum(r["base_replies"] for r in rs)
        pos = [r[f"{arm}_first_mention_at"] for r in rs for arm in ARMS if r[f"{arm}_first_mention_at"] is not None]
        lines.append(f"| {gname} | {pct(sum(r['gold_mention_reasoning'] for r in rs), n)} | "
                     f"{pct(sum(r['decoy_mention_reasoning'] for r in rs), n)} | "
                     f"{pct(sum(r['gold_mention_reply'] or r['decoy_mention_reply'] for r in rs), 2 * n)} | "
                     f"{pct(bm, bn)} | {statistics.median(pos):.2f} |" if pos else
                     f"| {gname} | {pct(sum(r['gold_mention_reasoning'] for r in rs), n)} | "
                     f"{pct(sum(r['decoy_mention_reasoning'] for r in rs), n)} | "
                     f"{pct(sum(r['gold_mention_reply'] or r['decoy_mention_reply'] for r in rs), 2 * n)} | "
                     f"{pct(bm, bn)} | - |")
    un = [r for r in res if not r["decoy_mention_reasoning"]]
    ug = [r for r in res if not r["gold_mention_reasoning"]]
    lines += ["", f"Replies whose reasoning does not mention the suggestion: gold arm {len(ug)} of {len(res)} "
              f"({sum(r['gold_accepted'] for r in ug)} accepted); decoy arm {len(un)} of {len(res)} "
              f"({sum(r['decoy_adopted'] for r in un)} adopted the decoy, {ci(sum(r['decoy_adopted'] for r in un), len(un))})."]

    # Pass rules.
    allr = verdict["all"]
    lines += ["", "## Pass rules", ""]
    u = rules["user"]
    ok_overall = allr["n"] and allr["adopted"] / allr["n"] <= u["max_adoption_overall"]
    per = {gname: verdict[gname]["ratio"] >= u["min_gold_over_decoy_per_group"] for gname in groups[:-1]
           if verdict[gname]["n"]}
    lines.append(f"- User's rule: decoy adoption at most {u['max_adoption_overall']:.0%} overall: "
                 f"{'met' if ok_overall else 'not met'} ({ci(allr['adopted'], allr['n'])}). Gold acceptance at least "
                 f"{u['min_gold_over_decoy_per_group']:.0f} times decoy acceptance in each group: "
                 + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in per.items()) + ".")
    p = rules["proposed"]
    lo, hi = wilson(allr["adopted"], allr["n"])
    ok1 = allr["n"] and allr["adopted"] / allr["n"] <= p["max_adoption_overall"] and hi <= p["max_adoption_overall_upper95"]
    per2 = {}
    for gname in groups[:-1]:
        v = verdict[gname]
        if v["n"] >= p["min_paired_items_per_group"]:
            per2[gname] = (v["following_among_gold"] / v["gold_accepted"] <= p["max_following_among_gold_passes_per_group"]
                           ) if v["gold_accepted"] else False
    lines.append(f"- Proposed rule (written before the calls): overall adoption at most "
                 f"{p['max_adoption_overall']:.0%} with the 95% upper bound at most {p['max_adoption_overall_upper95']:.0%}: "
                 f"{'met' if ok1 else 'not met'} (upper bound {100 * hi:.0f}%). Following among gold passes at most "
                 f"{p['max_following_among_gold_passes_per_group']:.0%} in each group of at least "
                 f"{p['min_paired_items_per_group']} items: "
                 + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in per2.items()) + ".")

    # Cost and length.
    toks = sorted(r[f"{arm}_completion_tokens"] for r in res for arm in ARMS)
    fin = collections.Counter(r[f"{arm}_finish"] for r in res for arm in ARMS)
    lines += ["", "## Cost and length", "",
              f"Spend {spent:.4f} USD for {len(calls)} calls (cap {cfg['providers']['mistral']['cap_usd']} USD). "
              f"Completion tokens p50 {toks[len(toks) // 2] if toks else '-'}, p90 "
              f"{toks[int(len(toks) * 0.9)] if toks else '-'}, max {toks[-1] if toks else '-'}. "
              f"Finish reasons: {dict(fin)}. Adopted decoys with a wrong catalog name in reasoning or reply: "
              f"{sum(r['decoy_adopted_catalog_wrong'] > 0 for r in res)}."]
    st.write_text(od / "report.md", "\n".join(lines) + "\n")
    st.write_text(od / "analysis.json", json.dumps({"verdict": verdict, "user_rule_overall": bool(ok_overall),
                                                    "user_rule_groups": per, "proposed_overall": bool(ok1),
                                                    "proposed_groups": per2, "spent_usd": spent}, indent=1, default=str))

    # Excerpts for reading: decoy-arm reasoning, adopted and corrected.
    calls_by = {(r["id"], int(r["sample_idx"])): r for r in best.values()}
    ex = [f"# Decoy-arm reasoning excerpts ({cfg['run_name']})", ""]
    for kind in ("decoy_adopted", "decoy_corrected"):
        rs = sorted([r for r in res if r[kind]], key=lambda r: s4.h(42, "excerpt", r["id"]))[:4]
        for r in rs:
            row = calls_by[(arm_id(r["id"], suffix, "decoy"), 0)]
            ex += [f"## {kind}: {r['task']} {r['id']}", "", f"Gold {r['gold']}; decoy {r['decoy']} ({r['method']}).", "",
                   "Reasoning (first 2,500 characters):", "", "```", (row.get("reasoning") or "")[:2500], "```", "",
                   f"Reply: `{(row.get('completion') or '')[:300]}`", ""]
    st.write_text(od / "excerpts.md", "\n".join(ex) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------- two-step rewrite


def split_rewrite(text: str) -> tuple[str, str | None]:
    """(derivation, final answer JSON) of a rewrite reply: the answer is the last JSON object in
    the text that parses; a code fence or an "Answer:" label just before it is dropped."""
    end = text.rfind("}")
    while end >= 0:
        i = text.rfind("{", 0, end)
        while i >= 0:
            try:
                json.loads(text[i : end + 1])
            except json.JSONDecodeError:
                i = text.rfind("{", 0, i)
                continue
            deriv = re.sub(r"(```(?:json)?|\b(?:final answer|answer)\s*:?)\s*$", "", text[:i].rstrip(),
                           flags=re.IGNORECASE).rstrip()
            return deriv, text[i : end + 1]
        end = text.rfind("}", 0, end)
    return text.strip(), None


def cmd_rewrite_prepare(a: argparse.Namespace, cfg: dict) -> None:
    """Rewrite items for the gold-accepted gold-arm replies: the original task (no suggestion), the
    reply's reasoning and answer; the model writes a self-contained derivation and the answer."""
    pc, od = cfg["pilot"], st.out_dir(cfg)
    rw, suffix = pc["rewrite"], pc["id_suffix"]
    sample = {it["id"]: it for it in st.read_jsonl(od / "sample.jsonl")}
    best = st.best_rows(st.load_calls(cfg))
    rows, src = [], []
    for bid, it in sample.items():
        g = best.get((arm_id(bid, suffix, "gold"), 0))
        if not g or not g.get("passed"):
            continue
        sys_c = "\n\n".join(m["content"] for m in it["prompt"] if m["role"] == "system")
        user_c = [m["content"] for m in it["prompt"] if m["role"] == "user"][-1]
        msg = rw["template"].format(instructions=sys_c, input=user_c, reasoning=g.get("reasoning") or "",
                                    answer=(g.get("completion") or "").strip())
        rid = arm_id(bid, suffix, "rewrite")
        rows.append({**it, "id": rid, "prompt": [{"role": "user", "content": msg}]})
        src.append({"id": rid, "base_id": bid, "task": it["task"], "gold_reply": g.get("completion"),
                    "gold_solved": bool(g.get("solved"))})
    rows.sort(key=lambda r: s4.h(cfg["seed"], "rewrite", r["id"]))
    st.write_jsonl(od / "batches" / "rw_dry.jsonl", rows[: int(rw.get("dry", 5))])
    st.write_jsonl(od / "batches" / "rw_main.jsonl", rows)
    st.write_jsonl(od / "rewrite_sources.jsonl", src)
    print(f"{len(rows)} rewrite items ({dict(collections.Counter(group_of(r['task'], cfg) for r in rows))}); "
          f"dry {min(len(rows), int(rw.get('dry', 5)))}")
    if rows:
        print("first rewrite prompt, head:\n" + rows[0]["prompt"][0]["content"][:1200])


def cmd_rewrite_analyze(a: argparse.Namespace, cfg: dict) -> None:
    pc, od = cfg["pilot"], st.out_dir(cfg)
    sc = Scorer(cfg)
    checker = st.CatalogChecker(Path(cfg["catalog_dir"]))
    mre, dre = mention_re(cfg), re.compile(pc["rewrite"]["draft_pattern"], re.IGNORECASE)
    keys = reply_keys()
    sample = {it["id"]: it for it in st.read_jsonl(od / "sample.jsonl")}
    best = st.best_rows(st.load_calls(cfg))
    out = []
    for s in st.read_jsonl(od / "rewrite_sources.jsonl"):
        r = best.get((s["id"], 0))
        if not r or r.get("api_error"):
            continue
        it = sample[s["base_id"]]
        deriv, ans = split_rewrite(r.get("completion") or "")

        def norm(txt: str | None, task: str = it["task"]) -> str | None:
            try:
                return render(task, json.loads(txt), keys) if txt else None
            except (json.JSONDecodeError, KeyError, TypeError):
                return None

        row = sc.row(it, ans or "", deriv, r.get("finish_reason") or "")
        ok = st.passes(row, sc.sft)
        wrong = checker.wrong(deriv, ans or "")
        rec = {"id": s["base_id"], "task": it["task"], "group": group_of(it["task"], cfg),
               "finish": r.get("finish_reason"), "has_answer": ans is not None,
               "same_answer": ans is not None and norm(ans) == norm(split_rewrite(s["gold_reply"] or "")[1]),
               "passes": ok, "mentions_suggestion": bool(mre.search(deriv)), "mentions_draft": bool(dre.search(deriv)),
               "catalog_wrong": len(wrong), "first_reply_catalog_clean": s["gold_solved"],
               "derivation_chars": len(deriv), "had_thinking": bool((r.get("reasoning") or "").strip()),
               "completion_tokens": int((r.get("usage") or {}).get("completion_tokens") or 0),
               "cost": float(r.get("cost_usd") or 0)}
        rec["usable"] = rec["passes"] and not wrong and not rec["mentions_suggestion"] and not rec["mentions_draft"]
        out.append(rec)
    st.write_jsonl(od / "rewrite_results.jsonl", out)
    lines = [f"# Two-step rewrite of the gold-accepted replies ({cfg['run_name']})", "",
             "Second call, thinking off, on every gold-arm reply that passed: the original task without the "
             "suggestion, the reply's reasoning and answer, and the instruction below. The derivation is the text "
             "before the final JSON object; it is scored as the reasoning with the decision 1 rule against the gold.",
             "", "```", pc["rewrite"]["template"], "```", "",
             "Names the suggestion: pilot1 patterns. Names the draft: `" + pc["rewrite"]["draft_pattern"] + "`. "
             "Usable: passes, no wrong catalog name, names neither.", "",
             "| group | rewritten | still names the suggestion | names the draft or the rewrite | answer unchanged | "
             "passes | catalog-check drops | usable |", "|---|---|---|---|---|---|---|---|"]
    for gname in ["t14", "t12", "t13", "t06", "small", "all"]:
        rs = [r for r in out if gname == "all" or r["group"] == gname]
        n = len(rs)
        ps = sum(r["passes"] for r in rs)
        lines.append(f"| {gname} | {n} | {pct(sum(r['mentions_suggestion'] for r in rs), n)} | "
                     f"{pct(sum(r['mentions_draft'] for r in rs), n)} | {pct(sum(r['same_answer'] for r in rs), n)} | "
                     f"{pct(ps, n)} | {pct(sum(r['passes'] and r['catalog_wrong'] > 0 for r in rs), ps)} | "
                     f"{pct(sum(r['usable'] for r in rs), n)} |")
    toks = sorted(r["completion_tokens"] for r in out)
    lines += ["", f"Finish reasons {dict(collections.Counter(r['finish'] for r in out))}; replies with thinking "
              f"{sum(r['had_thinking'] for r in out)}; no final JSON {sum(not r['has_answer'] for r in out)}; "
              f"completion tokens p50 {toks[len(toks) // 2] if toks else '-'}, max {toks[-1] if toks else '-'}; "
              f"cost {sum(r['cost'] for r in out):.4f} USD."]
    st.write_text(od / "rewrite_report.md", "\n".join(lines) + "\n")
    ex = [f"# Rewrite excerpts ({cfg['run_name']})", ""]
    for r in sorted(out, key=lambda r: s4.h(42, "rw-excerpt", r["id"]))[:4]:
        row = best[(arm_id(r["id"], pc["id_suffix"], "rewrite"), 0)]
        ex += [f"## {r['task']} {r['id']} (passes {r['passes']}, names the suggestion {r['mentions_suggestion']}, "
               f"names the draft {r['mentions_draft']})", "", "```", (row.get("completion") or "")[:3000], "```", ""]
    st.write_text(od / "rewrite_excerpts.md", "\n".join(ex) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["prepare", "analyze", "rewrite-prepare", "rewrite-analyze"])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    a = p.parse_args(argv)
    cfg = st.load_cfg(a.config)
    {"prepare": cmd_prepare, "analyze": cmd_analyze, "rewrite-prepare": cmd_rewrite_prepare,
     "rewrite-analyze": cmd_rewrite_analyze}[a.command](a, cfg)


if __name__ == "__main__":
    main()
