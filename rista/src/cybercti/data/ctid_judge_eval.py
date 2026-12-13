"""Track A vote rows to per-CVE labels, review rows and the pilot rule check.

Vote rows are the kit's common format (``votes/votes.jsonl``); ``answer`` holds what
``ctid_judge.parse_reply`` returned, or null. The rules are those of the track's
``pilot_rules.md``; this module only computes them.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

from cybercti.data.ctid_judge import (
    MAPPING_TYPES,
    TASK_OF,
    TASK_SPEC,
    secondary_after_primary,
    task_majorities,
    vote_label,
)

VOTERS = ("V1", "V2", "V3")
MTYPE_OF = {v: k for k, v in TASK_OF.items()}

def latest_votes(rows: list[dict], prompt_version: str) -> dict[str, dict[str, dict]]:
    """item_id -> voter slot -> final vote row of this prompt version.

    The last row that is not a content refusal wins; a slot refused on every route keeps
    its last refusal row (answer null, so the slot abstains).
    """
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r.get("prompt_version") != prompt_version:
            continue
        prev = out[r["item_id"]].get(r["voter"])
        if r.get("refused") and prev is not None and not prev.get("refused"):
            continue
        out[r["item_id"]][r["voter"]] = r
    return out


def refusal_rows(rows: list[dict], prompt_version: str) -> list[dict]:
    """Content refusal rows written by the kit (d642423 on) into votes.jsonl."""
    return [r for r in rows if r.get("prompt_version") == prompt_version and r.get("refused")]


def cve_labels(req: dict, votes: dict[str, dict], voters=VOTERS) -> dict[str, Any] | None:
    """Per-task majorities of one CVE, or None when a voter has no row yet."""
    if any(v not in votes for v in voters):
        return None
    answers = [
        votes[v].get("answer") if votes[v].get("parse_ok") else None for v in voters
    ]
    maj = task_majorities(answers)
    out: dict[str, Any] = {
        "item_id": req["item_id"],
        "cve": req["cve_id"],
        "subset": req["subset"],
        "voters": list(voters),
        "models": [votes[v].get("model_id") for v in voters],
        "tasks": {},
    }
    for task, m in maj.items():
        out["tasks"][task] = {
            "labels": m.labels,
            "majority": m.majority,
            "agreement": m.agreement,
            "valid_techniques": m.valid_techniques,
            "shown_primary": m.shown_primary,
        }
    return out


def task_question(task: str, shown_primary: list[str], names: dict[str, str]) -> str:
    _, question, _ = TASK_SPEC[task]
    if task == "t03":
        line = "Primary impact technique(s): " + "; ".join(
            f"{t} ({names.get(t, t)})" for t in shown_primary
        )
        return line + "\n\n" + question
    return question


def review_rows(
    lab: dict, req: dict, votes: dict[str, dict], names: dict[str, str], anchors: set[str]
) -> list[dict]:
    """Review rows (common format) for the tasks of one CVE that need a person.

    A task gets a row when its majority is a technique (an item) or there is no
    majority (a person decides). A "none" majority makes no item and no row.
    """
    rows = []
    for task in ("t01", "t02", "t03"):
        t = lab["tasks"][task]
        if t["agreement"] == "no_primary_majority" or t["majority"] == "none":
            continue
        mtype = MTYPE_OF[task]
        vrows = []
        for i, v in enumerate(lab["voters"]):
            row = votes[v]
            a = row.get("answer") if row.get("parse_ok") else None
            lst = a[mtype]["techniques"] if a else []
            ev = a[mtype]["evidence"] if a else ""
            vrows.append(
                {
                    "voter": v,
                    "model_id": row.get("model_id"),
                    "answer": t["labels"][i] if t["labels"] else None,
                    "techniques": lst,
                    "evidence": ev,
                }
            )
        iid = f"v2p-{task}_test_{lab['cve']}"
        rows.append(
            {
                "item_id": iid,
                "task": task,
                "subset": lab["subset"],
                "source_excerpt": req["excerpt"],
                "question": task_question(task, t["shown_primary"], names),
                "votes": vrows,
                "majority_label": t["majority"],
                "valid_techniques": t["valid_techniques"],
                "agreement": t["agreement"],
                "label_source": "ai_majority_pending_human",
                "anchor": iid in anchors,
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# Pilot rules
# --------------------------------------------------------------------------------------


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


API_ERROR_OUTCOMES = {"error", "quota", "no_usage", "rate_limited"}


def is_content_refusal(e: dict) -> bool:
    """A provider content-policy refusal of a prompt (orchestrator decision, Dec 10: not an
    API error). The kit records it as content_refused; rows from kit 98b3275 have outcome
    error with content_policy_violation in the error text."""
    return e.get("outcome") == "content_refused" or "content_policy_violation" in str(e.get("error") or "")


def call_stats(
    vote_rows: list[dict], error_rows: list[dict] | None = None, refused_rows: list[dict] | None = None
) -> dict[str, Any]:
    """Usage, API error, parse and evidence rates, overall and per voter.

    ``vote_rows`` are the final rows per slot (a refusal row when every route refused);
    ``refused_rows`` every content refusal row; ``error_rows`` are the kit's call_errors.jsonl rows
    (calls that failed after the client retries; the pair is tried again on the next run).
    The API error rate is errors / (votes + errors). Ledger refusals are counted apart.
    """
    error_rows = error_rows or []
    refused_rows = refused_rows or []

    def one(final: list[dict], errs: list[dict], refused: list[dict]) -> dict[str, Any]:
        rows = [r for r in final if not r.get("refused")]
        n = len(rows)
        # one refusal per (item, model): kit 98b3275 logged them as errors, later kits as rows
        seen: dict[tuple, dict] = {}
        for e in [*(e for e in errs if is_content_refusal(e)), *refused]:
            seen.setdefault((e.get("item_id"), e.get("model_id")), e)
        refusals = list(seen.values())
        api = [e for e in errs if e.get("outcome") in API_ERROR_OUTCOMES and not is_content_refusal(e)]
        subst = [r for r in rows if r.get("substitute_for")]
        no_usage = sum(1 for e in errs if e.get("outcome") == "no_usage") + sum(
            1 for r in rows if not r.get("usage")
        )
        parse_fail = sum(1 for r in rows if not r.get("parse_ok"))
        ev_ok = sum(1 for r in rows if r.get("evidence_ok"))
        cost_votes = sum(float(r.get("cost_usd") or 0) for r in rows)
        cost_err = sum(float(e.get("cost_usd") or 0) for e in api + refusals)
        return {
            "votes": n,
            "calls_with_errors": n + len(api),
            "missing_usage": no_usage,
            "api_errors": len(api),
            "api_error_rate": _rate(len(api), n + len(api)),
            "ledger_refusals": sum(1 for e in errs if e.get("outcome") == "refused"),
            "content_refusals": len(refusals),
            "content_refusal_rate": _rate(len(refusals), n + len(api) + len(refusals)),
            "content_refused_items": len({e.get("item_id") for e in refusals}),
            "content_refusals_by_model": dict(Counter(str(e.get("model_id")) for e in refusals)),
            "slots_refused_on_every_route": sum(1 for r in final if r.get("refused")),
            "substituted_votes": len(subst),
            "substitute_models": dict(Counter(str(r.get("model_id")) for r in subst)),
            "reasked": sum(1 for r in rows if r.get("reasked")),
            "parse_failures": parse_fail,
            "parse_failure_rate": _rate(parse_fail, n),
            "evidence_ok": ev_ok,
            "evidence_ok_rate": _rate(ev_ok, n),
            "cost_usd": round(cost_votes + cost_err, 6),
            "cost_usd_errors": round(cost_err, 6),
            "cost_per_vote": round((cost_votes + cost_err) / n, 6) if n else None,
            "providers": sorted({str(r.get("provider")) for r in rows}),
            "models": sorted({str(r.get("model_id")) for r in rows}),
            "input_tokens_mean": _mean([r.get("usage", {}).get("input_tokens") for r in rows]),
            "cached_input_tokens_mean": _mean([r.get("usage", {}).get("cached_input_tokens") for r in rows]),
            "output_tokens_mean": _mean([r.get("usage", {}).get("output_tokens") for r in rows]),
            "reasoning_tokens_mean": _mean(
                [r.get("usage", {}).get("reasoning_tokens") for r in rows]
            ),
        }

    by_voter: dict[str, list[dict]] = defaultdict(list)
    err_voter: dict[str, list[dict]] = defaultdict(list)
    ref_voter: dict[str, list[dict]] = defaultdict(list)
    for e in refused_rows:
        ref_voter[e["voter"]].append(e)
    for r in vote_rows:
        by_voter[r["voter"]].append(r)
    for e in error_rows:
        err_voter[e["voter"]].append(e)
    voters = sorted(set(by_voter) | set(err_voter))
    return {
        "all": one(vote_rows, error_rows, refused_rows),
        "per_voter": {v: one(by_voter[v], err_voter[v], ref_voter[v]) for v in voters},
    }


def _mean(vals: list[Any]) -> float | None:
    xs = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(statistics.mean(xs), 1) if xs else None


def majority_stats(labels: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    n = len(labels)
    for task in ("t01", "t02", "t03"):
        agree = Counter(lab["tasks"][task]["agreement"] for lab in labels)
        maj = Counter(
            "none"
            if lab["tasks"][task]["majority"] == "none"
            else ("technique" if lab["tasks"][task]["majority"] else "no_majority")
            for lab in labels
            if lab["tasks"][task]["agreement"] != "no_primary_majority"
        )
        eligible = n - agree.get("no_primary_majority", 0)
        has_major = maj.get("technique", 0) + maj.get("none", 0)
        out[task] = {
            "cves": n,
            "eligible": eligible,
            "agreement": dict(agree),
            "majority_technique": maj.get("technique", 0),
            "majority_none": maj.get("none", 0),
            "no_majority": maj.get("no_majority", 0),
            "majority_share": _rate(has_major, eligible),
            "split_share": _rate(maj.get("no_majority", 0), eligible),
        }
    return out


def _parent(t: str) -> str:
    return t.split(".", 1)[0]


def calibration_agreement(labels: list[dict], ctid: dict[str, dict[str, list[str]]]) -> dict:
    """Majority against CTID gold per task. ctid: cve -> task -> [gold, *valid]."""
    out: dict[str, Any] = {}
    for task in ("t01", "t02", "t03"):
        rows = [lab for lab in labels if ctid.get(lab["cve"], {}).get(task)]
        n = len(rows)
        in_set = first = parent = no_maj = none = 0
        for lab in rows:
            gold = ctid[lab["cve"]][task]
            m = lab["tasks"][task]["majority"]
            if m is None:
                no_maj += 1
                continue
            if m == "none":
                none += 1
                continue
            in_set += m in gold
            first += m == gold[0]
            parent += _parent(m) in {_parent(g) for g in gold}
        out[task] = {
            "cves_with_ctid_label": n,
            "majority_in_ctid_set": in_set,
            "majority_in_ctid_set_share": _rate(in_set, n),
            "majority_equals_ctid_first": first,
            "majority_same_parent_as_a_ctid_technique": parent,
            "same_parent_share": _rate(parent, n),
            "no_majority": no_maj,
            "majority_none": none,
        }
    return out


def voter_calibration(
    answers: dict[str, dict[str, Any] | None], ctid: dict[str, dict[str, list[str]]]
) -> dict[str, Any]:
    """One voter's own labels against CTID gold per task (pilot_rules_v3.md, V2 selection).

    answers: cve -> the voter's parsed answer, or None (no vote, refused or unparsable: no
    match). t01 and t02 use the first technique of the type; t03 the first secondary technique
    left after the voter's own primary list (as the generator does with the shown primary).
    The share is over the CVEs that have a CTID label for the task.
    """
    out: dict[str, Any] = {}
    for task in ("t01", "t02", "t03"):
        cves = [c for c in answers if ctid.get(c, {}).get(task)]
        in_set = first = parent = none = missing = 0
        for c in cves:
            a = answers[c]
            gold = ctid[c][task]
            if a is None:
                missing += 1
                continue
            if task == "t03":
                lab, _ = secondary_after_primary(a, a["primary_impact"]["techniques"])
            else:
                lab = vote_label(a, MTYPE_OF[task])
            if lab is None:
                missing += 1
                continue
            if lab == "none":
                none += 1
                continue
            in_set += lab in gold
            first += lab == gold[0]
            parent += _parent(lab) in {_parent(g) for g in gold}
        out[task] = {
            "cves_with_ctid_label": len(cves),
            "in_ctid_set": in_set,
            "in_ctid_set_share": _rate(in_set, len(cves)),
            "equals_ctid_first": first,
            "same_parent": parent,
            "same_parent_share": _rate(parent, len(cves)),
            "label_none": none,
            "no_vote_or_abstain": missing,
        }
    return out


def rules_1_to_4(a: dict[str, Any]) -> dict[str, Any]:
    """Rules 1 to 4 of the pilot rules on one call_stats block."""
    r = {
        "1_usage": a["missing_usage"] == 0,
        "2_api_errors": (a["api_error_rate"] or 0) <= 0.05,
        "3_parse": (a["parse_failure_rate"] or 0) <= 0.05,
        "4_evidence": (a["evidence_ok_rate"] or 0) >= 0.90,
    }
    r["pass"] = all(r.values())
    return r


def check_rules(
    *,
    calls: dict[str, Any],
    kev_major: dict[str, Any],
    calib: dict[str, Any],
    n_calibration: int,
    cost_projection: dict[str, Any],
) -> dict[str, Any]:
    """The pilot verdict per rule of pilot_rules.md."""
    a = calls["all"]
    r: dict[str, Any] = {}
    r["1_usage"] = {"missing_usage": a["missing_usage"], "pass": a["missing_usage"] == 0}
    r["2_api_errors"] = {"rate": a["api_error_rate"], "max": 0.05, "pass": (a["api_error_rate"] or 0) <= 0.05}
    r["3_parse"] = {"rate": a["parse_failure_rate"], "max": 0.05, "pass": (a["parse_failure_rate"] or 0) <= 0.05}
    r["4_evidence"] = {"rate": a["evidence_ok_rate"], "min": 0.90, "pass": (a["evidence_ok_rate"] or 0) >= 0.90}
    r["5_t01_majority"] = {"share": kev_major["t01"]["majority_share"], "min": 0.70, "pass": (kev_major["t01"]["majority_share"] or 0) >= 0.70}
    r["5_t02_majority"] = {"share": kev_major["t02"]["majority_share"], "min": 0.60, "pass": (kev_major["t02"]["majority_share"] or 0) >= 0.60}
    t3 = kev_major["t03"]
    r["5a_t03_go"] = {
        "split_share": t3["split_share"],
        "eligible": t3["eligible"],
        "max_split": 0.60,
        "min_eligible": 20,
        "go": t3["eligible"] >= 20 and (t3["split_share"] if t3["split_share"] is not None else 1) < 0.60,
    }
    c1 = calib["t01"]
    share = round(c1["majority_in_ctid_set"] / n_calibration, 4) if n_calibration else None
    r["6b_calibration_t01"] = {"share_of_calibration_cves": share, "min": 0.40, "pass": (share or 0) >= 0.40}
    r["7c_cost"] = cost_projection
    gating = ["1_usage", "2_api_errors", "3_parse", "4_evidence", "5_t01_majority", "5_t02_majority", "6b_calibration_t01"]
    r["pass"] = all(r[k]["pass"] for k in gating) and bool(cost_projection.get("pass"))
    return r


def cost_projection(
    per_provider: dict[str, dict[str, float]],
    remaining_kev: int,
    remaining_tier3: int,
    subcaps: dict[str, float],
    margin: float = 0.10,
) -> dict[str, Any]:
    """Rule (c). per_provider: provider -> {spent, calls}; projection in calls (one per CVE)."""
    out: dict[str, Any] = {"providers": {}}
    tier3_fit = remaining_tier3
    ok = True
    for prov, s in sorted(per_provider.items()):
        cap = subcaps[prov]
        per_call = s["per_call"] if "per_call" in s else (s["spent"] / s["calls"] if s["calls"] else 0.0)
        proj_kev = s["spent"] + per_call * remaining_kev
        proj_all = proj_kev + per_call * remaining_tier3
        kev_fits = proj_kev <= cap
        if per_call > 0:
            n3 = int(max(0.0, cap * (1 - margin) - proj_kev) / per_call + 1e-9)
        else:
            n3 = remaining_tier3
        fit3 = remaining_tier3 if proj_all <= cap else min(remaining_tier3, n3)
        tier3_fit = min(tier3_fit, fit3)
        ok = ok and kev_fits
        out["providers"][prov] = {
            "spent": round(s["spent"], 4),
            "calls": s["calls"],
            "cost_per_call": round(per_call, 6),
            "projected_with_kev": round(proj_kev, 4),
            "projected_with_kev_and_tier3": round(proj_all, 4),
            "subcap": cap,
            "kev_fits": kev_fits,
            "tier3_calls_that_fit": fit3,
        }
    out["tier3_calls_planned"] = tier3_fit if ok else 0
    out["tier3_cut"] = ok and tier3_fit < remaining_tier3
    out["pass"] = ok
    return out


def label_minutes(major: dict[str, Any]) -> dict[str, Any]:
    """Review minutes per item from the Phase 1 per-decision assumptions and pilot shares."""
    quick = {"t01": 1.0, "t02": 1.5, "t03": 2.0}
    full = {"t01": 4.0, "t02": 5.0, "t03": 6.0}
    out = {}
    for task, m in major.items():
        ag = m["agreement"]
        un = ag.get("unanimous", 0)
        two = ag.get("2_of_3", 0)
        sp = ag.get("split", 0)
        n = un + two + sp
        if not n:
            out[task] = None
            continue
        # unanimous: quick accept; 2 of 3 and split: full review
        mins = (un * quick[task] + (two + sp) * full[task]) / n
        out[task] = {"min_per_item": round(mins, 2), "unanimous_share": _rate(un, n)}
    return out


__all__ = [
    "MAPPING_TYPES",
    "calibration_agreement",
    "call_stats",
    "check_rules",
    "cost_projection",
    "cve_labels",
    "label_minutes",
    "latest_votes",
    "majority_stats",
    "review_rows",
]
