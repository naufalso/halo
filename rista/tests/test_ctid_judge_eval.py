"""Tests for track A vote aggregation and the pilot rule check."""

from __future__ import annotations

from cybercti.data import ctid_judge as cj
from cybercti.data import ctid_judge_eval as ev
from test_ctid_judge import EXCERPT, reply, resolver


def vote(voter, answer, cost=0.01, error=False):
    row = {
        "item_id": "v2p-A-CVE-2025-1",
        "task": "t01_t03",
        "voter": voter,
        "provider": {"V1": "openai", "V2": "meta", "V3": "baseten"}[voter],
        "model_id": f"m-{voter}",
        "prompt_version": cj.PROMPT_VERSION,
        "answer": answer,
        "parse_ok": answer is not None,
        "evidence_ok": bool(answer) and cj.check_evidence(answer, EXCERPT)[1],
        "usage": {} if error else {"input_tokens": 7000, "output_tokens": 300},
        "cost_usd": cost,
    }
    if error:
        row["error"] = "HTTP 500"
    return row


REQ = {"item_id": "v2p-A-CVE-2025-1", "cve_id": "CVE-2025-1", "subset": "new_kev_ai", "excerpt": EXCERPT}


def test_cve_labels_review_rows_and_stats():
    r = resolver()
    a1 = cj.parse_reply(reply(["T1190"], ["T1059.004"], []), r)
    a2 = cj.parse_reply(reply(["T1190"], ["T1059"], []), r)
    votes = {"V1": vote("V1", a1), "V2": vote("V2", a2), "V3": vote("V3", None)}
    assert ev.cve_labels(REQ, {"V1": votes["V1"]}) is None
    lab = ev.cve_labels(REQ, votes)
    assert lab["tasks"]["t01"]["majority"] == "T1190"
    assert lab["tasks"]["t02"]["majority"] is None  # T1059.004 vs T1059, V3 abstains
    assert lab["tasks"]["t03"]["agreement"] == "no_primary_majority"
    rows = ev.review_rows(lab, REQ, votes, r.names, {"v2p-t01_test_CVE-2025-1"})
    assert [x["task"] for x in rows] == ["t01", "t02"]
    assert rows[0]["anchor"] and not rows[1]["anchor"]
    assert rows[1]["majority_label"] is None and rows[1]["agreement"] == "split"
    assert rows[0]["votes"][2] == {"voter": "V3", "model_id": "m-V3", "answer": None, "techniques": [], "evidence": ""}
    ms = ev.majority_stats([lab])
    assert ms["t01"]["majority_share"] == 1.0 and ms["t02"]["no_majority"] == 1
    assert ms["t03"]["eligible"] == 0
    cs = ev.call_stats(list(votes.values()), [{"voter": "V3", "outcome": "error", "cost_usd": 0.1}, {"voter": "V3", "outcome": "refused"}])
    assert cs["all"]["api_errors"] == 1 and cs["all"]["missing_usage"] == 0 and cs["all"]["api_error_rate"] == 0.25
    assert cs["all"]["ledger_refusals"] == 1 and cs["per_voter"]["V3"]["api_errors"] == 1
    cs = ev.call_stats(list(votes.values()), [{"voter": "V2", "outcome": "error", "error": "400 content_policy_violation"}])
    assert cs["all"]["api_errors"] == 0 and cs["all"]["content_refusals"] == 1
    assert cs["all"]["parse_failures"] == 1


def test_calibration_and_rules():
    r = resolver()
    a = cj.parse_reply(reply(["T1190"], ["T1059"], []), r)
    votes = {v: vote(v, a) for v in ev.VOTERS}
    lab = ev.cve_labels(REQ, votes)
    cal = ev.calibration_agreement([lab], {"CVE-2025-1": {"t01": ["T1133", "T1190"], "t02": ["T1059.004"]}})
    assert cal["t01"]["majority_in_ctid_set"] == 1 and cal["t01"]["majority_equals_ctid_first"] == 0
    assert cal["t02"]["majority_in_ctid_set"] == 0 and cal["t02"]["same_parent_share"] == 1.0
    proj = ev.cost_projection({"openai": {"spent": 1.0, "calls": 100}}, 269, 300, {"openai": 62})
    assert proj["pass"] and not proj["tier3_cut"]
    proj = ev.cost_projection({"openai": {"spent": 10.0, "calls": 100}}, 269, 300, {"openai": 62})
    # 10 + 0.1 * 269 = 36.9 fits; tier 3 fits only (55.8 - 36.9) / 0.1 = 189 calls
    assert proj["pass"] and proj["tier3_cut"] and proj["tier3_calls_planned"] == 189
    proj = ev.cost_projection({"openai": {"spent": 30.0, "calls": 100}}, 269, 300, {"openai": 62})
    assert not proj["pass"]
    calls = ev.call_stats(list(votes.values()))
    v = ev.check_rules(
        calls=calls, kev_major=ev.majority_stats([lab]), calib=cal, n_calibration=1,
        cost_projection=ev.cost_projection({"openai": {"spent": 1.0, "calls": 100}}, 269, 300, {"openai": 62}),
    )
    assert v["pass"] and not v["5a_t03_go"]["go"]
    mins = ev.label_minutes(ev.majority_stats([lab]))
    assert mins["t01"]["min_per_item"] == 1.0


def test_refusal_rows_and_substitutes():
    r = resolver()
    a = cj.parse_reply(reply(["T1190"], ["T1059"], []), r)
    ref = {**vote("V2", None), "refused": "content_policy", "model_id": "muse-spark-1.3", "voter_name": "V2"}
    sub = {**vote("V2", a), "model_id": "muse-wonder-1.0", "voter_name": "V2_wonder", "substitute_for": "V2", "substitute_rank": 1}
    rows = [vote("V1", a), ref, sub, vote("V3", a)]
    lv = ev.latest_votes(rows + [dict(ref)], cj.PROMPT_VERSION)  # a late refusal row does not replace the vote
    assert lv[REQ["item_id"]]["V2"]["model_id"] == "muse-wonder-1.0"
    final = list(lv[REQ["item_id"]].values())
    old_err = {"item_id": REQ["item_id"], "voter": "V2", "model_id": "muse-spark-1.3", "outcome": "error", "error": "content_policy_violation"}
    cs = ev.call_stats(final, [old_err], ev.refusal_rows(rows, cj.PROMPT_VERSION))
    assert cs["all"]["content_refusals"] == 1 and cs["all"]["substituted_votes"] == 1
    assert cs["all"]["votes"] == 3 and cs["all"]["api_errors"] == 0
    # every route refused: the slot abstains and is counted
    lv = ev.latest_votes([vote("V1", a), ref, vote("V3", a)], cj.PROMPT_VERSION)
    final = list(lv[REQ["item_id"]].values())
    cs = ev.call_stats(final, [], [ref])
    assert cs["all"]["slots_refused_on_every_route"] == 1 and cs["all"]["votes"] == 2
    lab = ev.cve_labels(REQ, lv[REQ["item_id"]])
    assert lab["tasks"]["t01"]["majority"] == "T1190"


def test_voter_calibration_and_rules_1_to_4():
    r = resolver()
    a = cj.parse_reply(reply(["T1068"], ["T1059.004"], ["T1059", "T1005"]), r)
    b = cj.parse_reply(reply(["T1190"], ["T1005"], []), r)
    ctid = {
        "CVE-1": {"t01": ["T1068"], "t02": ["T1059"], "t03": ["T1005"]},
        "CVE-2": {"t01": ["T1055", "T1068"], "t02": ["T1059"]},
        "CVE-3": {"t01": ["T1190"]},
    }
    cal = ev.voter_calibration({"CVE-1": a, "CVE-2": b, "CVE-3": None}, ctid)
    assert cal["t01"]["in_ctid_set"] == 1 and cal["t01"]["cves_with_ctid_label"] == 3
    assert cal["t01"]["no_vote_or_abstain"] == 1  # a missing vote is no match
    assert cal["t02"]["in_ctid_set"] == 0 and cal["t02"]["same_parent"] == 1
    # t03 drops the voter's own primary and its parent: T1059 goes, T1005 stays
    assert cal["t03"]["in_ctid_set"] == 1
    st = ev.call_stats([vote("V1", a), vote("V3", None)])["all"]
    assert ev.rules_1_to_4(st)["3_parse"] is False
