"""Draft scorers for all 19 tasks and actor/attribution benchmarks (ours + Minerva)."""

from __future__ import annotations

import fnmatch
import json
import re
import time
from typing import Any

import regex
import yaml
from pydantic import ValidationError

from cybercti.catalogs import (
    AttackCatalog,
    CatalogBundle,
    normalize_capec_id,
    normalize_cwe_id,
    normalize_group_key,
    normalize_mitigation_id,
    normalize_tactic_id,
    normalize_technique_id,
    parent_technique_id,
    parse_cvss31,
    parse_cvss40,
)
from cybercti.catalogs.cvss import cvss_metric_credit
from cybercti.schema import Item, validate_reply
from cybercti.scoring.benchmarks import (
    score_ifeval,
    score_math_exact,
    score_mcq,
    score_ner_f1,
    score_refusal,
    score_tool_call_exact,
)
from cybercti.scoring.parsing import parse_json_text, strip_reasoning
from cybercti.scoring.types import ScoreResult
from cybercti.tasks import TaskSpec, get_task

_EXACT_TECHNIQUE_RE = re.compile(r"^\s*(T\d{4}(?:\.\d{3})?)\s*$", re.IGNORECASE)
_EXACT_TACTIC_RE = re.compile(r"^\s*(TA\d{4})\s*$", re.IGNORECASE)
_EXACT_MITIGATION_RE = re.compile(r"^\s*(M\d{4})\s*$", re.IGNORECASE)
_EXACT_CWE_RE = re.compile(r"^\s*(?:CWE-)?(\d+)\s*$", re.IGNORECASE)
_EXACT_CAPEC_RE = re.compile(r"^\s*(?:CAPEC-)?(\d+)\s*$", re.IGNORECASE)

_ATTRIBUTION_WEIGHTS = (1.0, 0.3, 0.1)
_PAREN_NOTE_RE = re.compile(r"\([^()]*\)")


def _exact_technique(value: str) -> str | None:
    match = _EXACT_TECHNIQUE_RE.match(value)
    return match.group(1).upper() if match else None


def _exact_tactic(value: str) -> str | None:
    match = _EXACT_TACTIC_RE.match(value)
    return match.group(1).upper() if match else None


def _exact_mitigation(value: str) -> str | None:
    match = _EXACT_MITIGATION_RE.match(value)
    return match.group(1).upper() if match else None


def _exact_cwe(value: str) -> str | None:
    match = _EXACT_CWE_RE.match(value)
    return normalize_cwe_id(match.group(1)) if match else None


def _exact_capec(value: str) -> str | None:
    match = _EXACT_CAPEC_RE.match(value)
    return normalize_capec_id(match.group(1)) if match else None


def _dedup_preserve(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _set_f1(pred_set: set[str], gold_set: set[str]) -> float:
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    return 2.0 * len(pred_set & gold_set) / (len(pred_set) + len(gold_set))


def _technique_pair_credit(
    pred_id: str,
    gold_id: str,
    attack: AttackCatalog | None,
) -> tuple[float, float, str]:
    if pred_id == gold_id:
        return 1.0, 1.0, "exact"
    if parent_technique_id(pred_id) == parent_technique_id(gold_id):
        return 0.5, 0.5, "same_parent"
    if attack is not None:
        pred_tactics = attack.tactics_for_technique(pred_id)
        gold_tactics = attack.tactics_for_technique(gold_id)
        if pred_tactics and gold_tactics and (pred_tactics & gold_tactics):
            return 0.2, 0.0, "same_tactic"
    return 0.0, 0.0, "none"


def _score_technique(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_id = _exact_technique(payload["technique"])
    gold = item.parsed_answer()
    raw_golds = [gold["technique"], *item.meta.extra.get("valid_techniques", [])]
    gold_ids = [tid for g in raw_golds if (tid := normalize_technique_id(str(g))) is not None]
    level = get_task(item.task).technique_level
    if level == "parent":
        # The source benchmark scores main techniques: compare parents on both sides.
        if pred_id is not None:
            pred_id = parent_technique_id(pred_id)
        gold_ids = _dedup_preserve([parent_technique_id(g) for g in gold_ids])

    if pred_id is None or not gold_ids:
        return 0.0, 0.0, False, {"match": "invalid_id", "pred": payload["technique"]}

    attack = catalogs.attack if catalogs else None
    best_our = 0.0
    best_minerva = 0.0
    best_tier = "none"
    for gid in gold_ids:
        our, minerva, tier = _technique_pair_credit(pred_id, gid, attack)
        if our > best_our:
            best_our = our
            best_tier = tier
        best_minerva = max(best_minerva, minerva)

    return (
        best_our,
        best_minerva,
        best_our == 1.0,
        {"match": best_tier, "pred": pred_id, "gold": gold_ids, "level": level},
    )


def _score_set_f1(
    item: Item,
    payload: dict[str, Any],
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_tokens = _dedup_preserve(
        [_exact_tactic(v) or f"__invalid__:{v.strip()}" for v in payload["tactics"]]
    )
    gold_raw = item.parsed_answer()["tactics"]
    gold_tokens = _dedup_preserve(
        [normalize_tactic_id(str(v)) or str(v).strip() for v in gold_raw]
    )
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    f1 = _set_f1(pred_set, gold_set)
    return f1, f1, pred_set == gold_set, {"pred": pred_tokens, "gold": gold_tokens}


def _score_cwe_against_gold(
    pred_tokens: list[str],
    gold_raw: list[Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    gold_tokens = _dedup_preserve(
        [normalize_cwe_id(str(v)) or str(v).strip() for v in gold_raw]
    )
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    minerva_f1 = _set_f1(pred_set, gold_set)

    if not pred_tokens and not gold_tokens:
        return 1.0, 1.0, True, {"pred": pred_tokens, "gold": gold_tokens}
    if not pred_tokens or not gold_tokens:
        return 0.0, minerva_f1, False, {"pred": pred_tokens, "gold": gold_tokens}

    cwe_cat = catalogs.cwe if catalogs else None

    def pair_credit(p: str, g: str) -> float:
        if p == g:
            return 1.0
        if p.startswith("__invalid__:") or cwe_cat is None:
            return 0.0
        dist = cwe_cat.distance(p, g, max_dist=2)
        if dist == 1:
            return 0.5
        if dist == 2:
            return 0.25
        return 0.0

    prec = sum(max(pair_credit(p, g) for g in gold_tokens) for p in pred_tokens) / len(pred_tokens)
    rec = sum(max(pair_credit(p, g) for p in pred_tokens) for g in gold_tokens) / len(gold_tokens)
    soft_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return (
        soft_f1,
        minerva_f1,
        pred_set == gold_set,
        {"precision": prec, "recall": rec, "pred": pred_tokens, "gold": gold_tokens},
    )


def _score_cwe_soft_f1(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_tokens = _dedup_preserve(
        [_exact_cwe(v) or f"__invalid__:{v.strip()}" for v in payload["cwe"]]
    )
    gold_raw = item.parsed_answer()["cwe"]
    alt_golds = [
        [str(alt)]
        for alt in item.meta.extra.get("valid_cwe_alternatives", [])
        if str(alt).strip()
    ]
    gold_options = [gold_raw, *alt_golds]
    candidates = [_score_cwe_against_gold(pred_tokens, opt, catalogs) for opt in gold_options]
    return max(candidates, key=lambda res: (res[0], res[1], res[2]))


def _score_mitigation_soft_f1(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_tokens = _dedup_preserve(
        [_exact_mitigation(v) or f"__invalid__:{v.strip()}" for v in payload["mitigations"]]
    )
    gold_raw = item.parsed_answer()["mitigations"]
    gold_tokens = _dedup_preserve(
        [normalize_mitigation_id(str(v)) or str(v).strip() for v in gold_raw]
    )
    gold_set = set(gold_tokens)
    pred_set = set(pred_tokens)
    minerva_f1 = _set_f1(pred_set, gold_set)

    parent_only_set: set[str] = {
        normalize_mitigation_id(str(v)) or str(v).strip()
        for v in item.meta.extra.get("parent_mitigations", [])
    } - gold_set
    if not parent_only_set and catalogs and catalogs.attack and item.meta.extra.get("technique"):
        _, attack_parent = catalogs.attack.mitigations_for_technique(
            str(item.meta.extra["technique"])
        )
        parent_only_set = set(attack_parent) - gold_set

    if not pred_tokens and not gold_tokens and not parent_only_set:
        return 1.0, 1.0, True, {"pred": pred_tokens, "gold": gold_tokens}
    if not pred_tokens:
        return 0.0, minerva_f1, False, {"pred": pred_tokens, "gold": gold_tokens}

    def pred_credit(p: str) -> float:
        if p in gold_set:
            return 1.0
        if p in parent_only_set:
            return 0.5
        return 0.0

    # Parent-only mitigations earn half credit in precision only: they are not
    # counted as wrong, but they never cover a missed gold mitigation. Giving them
    # recall credit let a parent-only hedge beat a correct committed answer
    # (docs/decisions.md, D-a, Dec 4).
    prec = sum(pred_credit(p) for p in pred_tokens) / len(pred_tokens)
    has_parent_hit = any(p in parent_only_set for p in pred_tokens)
    if gold_tokens:
        rec = sum(1.0 for g in gold_tokens if g in pred_set) / len(gold_tokens)
    else:
        rec = 0.5 if has_parent_hit else 0.0

    soft_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return (
        soft_f1,
        minerva_f1,
        pred_set == gold_set,
        {
            "precision": prec,
            "recall": rec,
            "pred": pred_tokens,
            "gold": gold_tokens,
            "parent_only": sorted(parent_only_set),
        },
    )


def _score_cvss(
    item: Item,
    payload: dict[str, Any],
    spec: TaskSpec,
    catalogs: CatalogBundle | None,
) -> tuple[float, float | None, bool, dict[str, Any]]:
    is_v4 = spec.scorer == "cvss_v40"
    lookup = catalogs.cvss4_lookup if catalogs else None
    parser = (lambda v: parse_cvss40(v, lookup=lookup)) if is_v4 else parse_cvss31

    pred_vec = parser(payload["vector"])
    if pred_vec is None:
        return (
            0.0,
            0.0 if spec.has_minerva_score else None,
            False,
            {"valid": False, "pred": payload["vector"]},
        )

    gold_raw = [item.parsed_answer()["vector"], *item.meta.extra.get("valid_vectors", [])]
    gold_vecs = [parsed for g in gold_raw if (parsed := parser(str(g))) is not None]
    if not gold_vecs:
        raise ValueError(f"Item {item.id!r} has no valid gold CVSS vector")

    best_our = 0.0
    best_minerva = 0.0
    exact_match = False
    for gvec in gold_vecs:
        gap = abs(pred_vec.base_score - gvec.base_score)
        gap_term = max(0.0, 1.0 - gap / 10.0)
        our = 0.8 * cvss_metric_credit(pred_vec, gvec) + 0.2 * gap_term
        best_our = max(best_our, our)
        best_minerva = max(best_minerva, gap_term)
        if pred_vec.metrics == gvec.metrics:
            exact_match = True

    return (
        best_our,
        best_minerva if spec.has_minerva_score else None,
        exact_match,
        {"valid": True, "pred_score": pred_vec.base_score},
    )


def _group_matches(
    candidate: str,
    gold_groups: list[str],
    extra_aliases: list[str],
    attack: AttackCatalog | None,
) -> bool:
    # "APT41 (Winnti)" names APT41; the note in parentheses is not a second guess.
    outer = _PAREN_NOTE_RE.sub(" ", candidate).strip()
    if outer:
        candidate = outer
    if attack is not None:
        return attack.same_group(candidate, gold_groups, extra_aliases=extra_aliases)
    cand_key = normalize_group_key(candidate)
    if not cand_key:
        return False
    gold_keys = {normalize_group_key(g) for g in [*gold_groups, *extra_aliases]} - {""}
    return cand_key in gold_keys


def _score_attribution(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_groups = [str(g).strip() for g in payload["groups"] if str(g).strip()]
    gold_groups = [str(g).strip() for g in item.parsed_answer()["groups"] if str(g).strip()]
    extra_aliases = [str(a).strip() for a in item.meta.extra.get("gold_aliases", [])]
    attack = catalogs.attack if catalogs else None

    our_score = 0.0
    matched_rank: int | None = None
    if 1 <= len(pred_groups) <= 3:
        for idx, cand in enumerate(pred_groups):
            if _group_matches(cand, gold_groups, extra_aliases, attack):
                our_score = _ATTRIBUTION_WEIGHTS[idx]
                matched_rank = idx + 1
                break

    # Minerva splits on commas and awards 1.0 if any token matches an alias.
    minerva_tokens = [
        tok.strip()
        for entry in pred_groups
        for tok in entry.split(",")
        if tok.strip()
    ]
    minerva_score = (
        1.0
        if any(_group_matches(tok, gold_groups, extra_aliases, attack) for tok in minerva_tokens)
        else 0.0
    )

    return (
        our_score,
        minerva_score,
        our_score == 1.0,
        {"matched_rank": matched_rank, "count": len(pred_groups)},
    )


def _score_capec(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, float, bool, dict[str, Any]]:
    pred_id = _exact_capec(payload["capec"])
    gold_raw = [item.parsed_answer()["capec"], *item.meta.extra.get("valid_capecs", [])]
    gold_ids = [cid for g in gold_raw if (cid := normalize_capec_id(str(g))) is not None]

    if pred_id is None or not gold_ids:
        return 0.0, 0.0, False, {"pred": payload["capec"]}

    capec_cat = catalogs.capec if catalogs else None
    best_our = 0.0
    best_minerva = 0.0
    for gid in gold_ids:
        if pred_id == gid:
            best_our = 1.0
            best_minerva = 1.0
        elif capec_cat is not None and capec_cat.is_parent_or_child(pred_id, gid):
            best_our = max(best_our, 0.5)

    return best_our, best_minerva, best_our == 1.0, {"pred": pred_id, "gold": gold_ids}


def _score_cited_profile(
    item: Item,
    payload: dict[str, Any],
    catalogs: CatalogBundle | None,
) -> tuple[float, None, bool, dict[str, Any]]:
    claims: list[dict[str, Any]] = payload["claims"]
    sentence_techniques: dict[str, list[str]] = item.meta.extra.get("sentence_techniques", {})
    gold_claims = item.parsed_answer()["claims"]
    gold_techs = _dedup_preserve(
        [
            tid
            for c in gold_claims
            if (tid := normalize_technique_id(str(c["technique"]))) is not None
        ]
    )

    if not claims and not gold_techs:
        return 1.0, None, True, {"precision": 1.0, "recall": 1.0}
    if not claims or not gold_techs:
        return 0.0, None, False, {"precision": 0.0, "recall": 0.0}

    attack = catalogs.attack if catalogs else None
    claim_credits: list[float] = []
    seen_techs: set[str] = set()
    gold_best: dict[str, float] = {g: 0.0 for g in gold_techs}

    for claim in claims:
        tech = _exact_technique(str(claim["technique"]))
        ev_ids = _dedup_preserve([str(s).strip() for s in claim["evidence"] if str(s).strip()])
        if tech is None or not ev_ids or tech in seen_techs:
            claim_credits.append(0.0)
            continue
        seen_techs.add(tech)

        ev_scores: list[float] = []
        for sid in ev_ids:
            supported = [
                tid
                for raw_tid in sentence_techniques.get(sid, [])
                if (tid := normalize_technique_id(str(raw_tid))) is not None
            ]
            sid_credit = max(
                (_technique_pair_credit(tech, s, attack)[0] for s in supported),
                default=0.0,
            )
            ev_scores.append(sid_credit)

        c_credit = sum(ev_scores) / len(ev_ids)
        claim_credits.append(c_credit)
        if c_credit > 0.0:
            for gid in gold_techs:
                t_credit, _, _ = _technique_pair_credit(tech, gid, attack)
                gold_best[gid] = max(gold_best[gid], c_credit * t_credit)

    prec = sum(claim_credits) / len(claims)
    rec = sum(gold_best.values()) / len(gold_techs)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return f1, None, f1 == 1.0, {"precision": prec, "recall": rec}


def _has_non_wildcard_value(node: Any) -> bool:
    if isinstance(node, dict):
        return any(_has_non_wildcard_value(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_non_wildcard_value(v) for v in node)
    if node is None:
        return False
    text = str(node).strip()
    return bool(text) and set(text) - {"*", "?"} != set()


# Python's re has no match timeout, so a hostile |re pattern such as (a|aa)*$ could
# backtrack for hours on one event field. Two limits apply (D-f):
# - SIGMA_RULE_BUDGET_S: CPU time of the scoring thread for all matching of one
#   rule, checked before each match, so GIL waits in a busy pool do not count and
#   many slow-but-finishing patterns cannot add up.
# - SIGMA_REGEX_TIMEOUT_S: wall-clock cap on one regex match, enforced inside the
#   regex package (the only clock it offers). It is as large as the rule budget so
#   a legitimate match is not cut short on a loaded node.
# A rule that runs out of time fails the validity gate.
SIGMA_RULE_BUDGET_S = 2.0
SIGMA_REGEX_TIMEOUT_S = 2.0


class SigmaRegexTimeoutError(Exception):
    """A Sigma rule ran out of matching time."""


def _match_sigma_scalar(
    actual: Any, pattern: Any, modifier: str | None, deadline: float | None = None
) -> bool:
    if deadline is not None and time.thread_time() > deadline:
        raise SigmaRegexTimeoutError(f"rule exceeded {SIGMA_RULE_BUDGET_S} s")
    if actual is None:
        return False
    actual_str = str(actual)
    pat_str = str(pattern)
    if modifier == "contains":
        return pat_str.lower() in actual_str.lower()
    if modifier == "startswith":
        return actual_str.lower().startswith(pat_str.lower())
    if modifier == "endswith":
        return actual_str.lower().endswith(pat_str.lower())
    if modifier == "re":
        try:
            return regex.search(pat_str, actual_str, timeout=SIGMA_REGEX_TIMEOUT_S) is not None
        except TimeoutError as exc:
            raise SigmaRegexTimeoutError(pat_str) from exc
        except regex.error as exc:
            raise ValueError(f"Invalid Sigma regex {pat_str!r}: {exc}") from exc
    return fnmatch.fnmatchcase(actual_str.lower(), pat_str.lower())


def _match_sigma_item(
    event: dict[str, Any], sel_item: dict[str, Any], deadline: float | None = None
) -> bool:
    for raw_field, expected in sel_item.items():
        parts = str(raw_field).split("|")
        field = parts[0]
        mods = set(parts[1:])
        actual = event.get(field)
        str_mod = next((m for m in ("contains", "startswith", "endswith", "re") if m in mods), None)

        if isinstance(expected, list):
            if "all" in mods:
                if not all(_match_sigma_scalar(actual, val, str_mod, deadline) for val in expected):
                    return False
            elif not any(_match_sigma_scalar(actual, val, str_mod, deadline) for val in expected):
                return False
        elif not _match_sigma_scalar(actual, expected, str_mod, deadline):
            return False
    return True


def _eval_selection(
    selection: Any, event: dict[str, Any], deadline: float | None = None
) -> bool:
    if isinstance(selection, dict):
        return _match_sigma_item(event, selection, deadline)
    if isinstance(selection, list):
        return any(
            _match_sigma_item(event, item, deadline) if isinstance(item, dict) else False
            for item in selection
        )
    return False


def _eval_sigma_condition(
    condition: str,
    selections: dict[str, Any],
    event: dict[str, Any],
    deadline: float | None = None,
) -> bool | None:
    tokens = re.findall(r"\(|\)|[^\s()]+", condition.strip())
    pos = 0

    def eval_term(tok: str) -> bool:
        if tok not in selections:
            raise ValueError(f"Unknown Sigma selection {tok!r}")
        return _eval_selection(selections[tok], event, deadline)

    def parse_expr() -> bool:
        return parse_or()

    def parse_or() -> bool:
        val = parse_and()
        while pos < len(tokens) and tokens[pos].lower() == "or":
            _advance()
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_not()
        while pos < len(tokens) and tokens[pos].lower() == "and":
            _advance()
            rhs = parse_not()
            val = val and rhs
        return val

    def parse_not() -> bool:
        if pos < len(tokens) and tokens[pos].lower() == "not":
            _advance()
            return not parse_not()
        return parse_primary()

    def parse_quantifier() -> bool | None:
        nonlocal pos
        if pos + 2 < len(tokens) and tokens[pos + 1].lower() == "of":
            quant = tokens[pos].lower()
            target = tokens[pos + 2]
            pos += 3
            if target.lower() == "them":
                matched_names = list(selections.keys())
            else:
                matched_names = [n for n in selections if fnmatch.fnmatchcase(n, target)]
            if not matched_names:
                return False
            hits = sum(1 for n in matched_names if _eval_selection(selections[n], event, deadline))
            if quant == "all":
                return hits == len(matched_names)
            if quant.isdigit():
                return hits >= int(quant)
            raise ValueError(f"Unsupported Sigma quantifier {quant!r}")
        return None

    def parse_primary() -> bool:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Unexpected end of Sigma condition")
        qres = parse_quantifier()
        if qres is not None:
            return qres
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_expr()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("Unclosed '(' in Sigma condition")
            pos += 1
            return val
        pos += 1
        return eval_term(tok)

    def _advance() -> None:
        nonlocal pos
        pos += 1

    try:
        result = parse_expr()
        if pos != len(tokens):
            return None
        return result
    except (ValueError, RecursionError):
        # RecursionError: a condition such as "not not not ..." nested past the
        # interpreter limit. It is an invalid rule, not a scorer crash.
        return None


_MAX_SIGMA_REGEX_CHARS = 512


def _validate_sigma_regexes(selections: dict[str, Any]) -> str | None:
    def walk_item(sel_item: Any) -> str | None:
        if not isinstance(sel_item, dict):
            return None
        for raw_field, expected in sel_item.items():
            mods = set(str(raw_field).split("|")[1:])
            if "re" not in mods:
                continue
            patterns = expected if isinstance(expected, list) else [expected]
            for pat in patterns:
                pat_str = str(pat)
                if len(pat_str) > _MAX_SIGMA_REGEX_CHARS:
                    return f"Sigma regex longer than {_MAX_SIGMA_REGEX_CHARS} characters"
                try:
                    regex.compile(pat_str)
                except regex.error as exc:
                    return f"invalid Sigma regex {pat!r}: {exc}"
        return None

    for sel in selections.values():
        items = sel if isinstance(sel, list) else [sel]
        for sub in items:
            err = walk_item(sub)
            if err is not None:
                return err
    return None


def _score_sigma_exec(
    item: Item,
    payload: dict[str, Any],
) -> tuple[float, None, bool, dict[str, Any]]:
    attack_events: list[dict[str, Any]] = item.meta.extra.get("attack_events", [])
    normal_events: list[dict[str, Any]] = item.meta.extra.get("normal_events", [])
    if not attack_events or not normal_events:
        # Without normal events the false alarm rate is undefined and a
        # match-everything rule would score 1.0, so the item cannot be scored.
        raise ValueError(
            f"t19 item {item.id} needs both attack_events and normal_events in meta.extra"
        )
    try:
        # Sigma rules never need YAML aliases, and an alias bomb expands into an
        # exponentially large structure when the matcher walks it.
        if any(isinstance(tok, yaml.AliasToken) for tok in yaml.scan(payload["rule"])):
            return 0.0, None, False, {"valid": False, "error": "YAML aliases are not allowed"}
        rule = yaml.safe_load(payload["rule"])
    except (yaml.YAMLError, RecursionError) as exc:
        return 0.0, None, False, {"valid": False, "error": f"invalid YAML: {exc}"}

    if not isinstance(rule, dict):
        return 0.0, None, False, {"valid": False, "error": "Sigma rule must be a YAML mapping"}

    title = rule.get("title")
    logsource = rule.get("logsource")
    detection = rule.get("detection")
    if not isinstance(title, str) or not title.strip():
        return 0.0, None, False, {"valid": False, "error": "missing title"}
    if not isinstance(logsource, dict) or not logsource:
        return 0.0, None, False, {"valid": False, "error": "missing logsource"}
    if not isinstance(detection, dict) or not isinstance(detection.get("condition"), str):
        return 0.0, None, False, {"valid": False, "error": "missing detection.condition"}

    # YAML turns a key such as 1: into an int; condition tokens are strings.
    selections: dict[str, Any] = {}
    for key, value in detection.items():
        if key in ("condition", "timeframe"):
            continue
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            return 0.0, None, False, {"valid": False, "error": f"bad selection name {key!r}"}
        if str(key) in selections:
            return 0.0, None, False, {"valid": False, "error": f"duplicate selection {key!r}"}
        selections[str(key)] = value
    if not selections or not _has_non_wildcard_value(selections):
        return 0.0, None, False, {"valid": False, "error": "empty or wildcard-only detection"}
    regex_err = _validate_sigma_regexes(selections)
    if regex_err is not None:
        return 0.0, None, False, {"valid": False, "error": regex_err}

    condition = detection["condition"]

    # CPU time of this thread, so waiting for the GIL in a busy worker pool does
    # not count against the rule.
    deadline = time.thread_time() + SIGMA_RULE_BUDGET_S
    try:
        # Validate condition syntax on a probe event before scoring.
        probe = attack_events[0]
        if _eval_sigma_condition(condition, selections, probe, deadline) is None:
            return 0.0, None, False, {"valid": False, "error": "invalid detection.condition"}
        attack_hits = sum(
            1 for ev in attack_events if _eval_sigma_condition(condition, selections, ev, deadline)
        )
        normal_hits = sum(
            1 for ev in normal_events if _eval_sigma_condition(condition, selections, ev, deadline)
        )
    except SigmaRegexTimeoutError as exc:
        return 0.0, None, False, {"valid": False, "error": f"Sigma rule timed out: {exc}"}
    attack_rate = attack_hits / len(attack_events)
    false_alarm_rate = normal_hits / len(normal_events)

    expected_ls = item.meta.extra.get("logsource", {})
    ls_ok = bool(expected_ls) and all(
        str(logsource.get(k, "")).lower() == str(v).lower() for k, v in expected_ls.items()
    )

    expected_tech = str(item.meta.extra.get("technique", "")).lower()
    raw_tags = rule.get("tags") or []
    tags = {str(t).lower() for t in raw_tags} if isinstance(raw_tags, list) else set()
    tag_ok = bool(expected_tech) and f"attack.{expected_tech}" in tags

    # Detection credit is discounted by the false alarm rate so a rule that fires
    # on every event earns no detection credit (docs/03_rewards.md, D-b, Dec 4).
    # A rule that fires on no attack event detects nothing and scores 0, so the
    # quiet-rule and metadata terms cannot be farmed with a dead rule (D-f).
    if attack_hits == 0:
        total = 0.0
    else:
        total = (
            0.6 * attack_rate * (1.0 - false_alarm_rate)
            + 0.2 * (1.0 - false_alarm_rate)
            + 0.1 * (1.0 if ls_ok else 0.0)
            + 0.1 * (1.0 if tag_ok else 0.0)
        )
    correct = (
        bool(attack_events)
        and attack_rate == 1.0
        and false_alarm_rate == 0.0
        and ls_ok
        and (tag_ok if expected_tech else True)
    )
    return (
        total,
        None,
        correct,
        {
            "valid": True,
            "attack_rate": attack_rate,
            "false_alarm_rate": false_alarm_rate,
            "logsource_match": ls_ok,
            "tag_match": tag_ok,
        },
    )


# A MATH answer is LaTeX inside a JSON string, and models often leave its backslashes
# unescaped: `"3\sqrt{13}"` is invalid JSON, and `"\frac{1}{2}"` decodes to a form feed
# plus "rac{1}{2}". Either way the answer is read from the raw text instead.
_MATH_ANSWER_RE = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)
_JSON_CONTROL_RE = re.compile(r"[\x00-\x1f]")


def _math_answer_fallback(
    answer: str,
    parsed: dict[str, Any] | None,
    err: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    value = parsed.get("answer") if parsed is not None else None
    if isinstance(value, str) and not _JSON_CONTROL_RE.search(value):
        return parsed, err
    # A bare JSON number ({"answer": 4}) is a valid answer; score it as its text.
    if isinstance(value, int | float) and not isinstance(value, bool) and parsed is not None:
        return {**parsed, "answer": json.dumps(value)}, None
    matches = list(_MATH_ANSWER_RE.finditer(answer))
    if len(matches) != 1:
        return parsed, err
    # Re-escape the matched string where it stands and parse the whole reply again, so a
    # reply that is not one object with a string "answer" (a list, a nested object) still fails.
    match = matches[0]
    raw = match.group(1).replace("\\\\", "\\").replace('\\"', '"')
    repaired = answer[: match.start(1) - 1] + json.dumps(raw) + answer[match.end(1) + 1 :]
    reparsed, reerr = parse_json_text(repaired)
    if reparsed is None or not isinstance(reparsed.get("answer"), str):
        return parsed, err if err is not None else reerr
    return reparsed, None


def score(
    item: Item,
    completion: str,
    *,
    catalogs: CatalogBundle | None = None,
    reasoning_separated: bool = False,
    truncated: bool = False,
) -> ScoreResult:
    """Score a model completion for ``item`` and return our score plus Minerva's.

    ``reasoning_separated``: the server's reasoning parser already moved the
    reasoning out of ``completion``, so it is scored as is. Otherwise the
    fallback ``strip_reasoning`` rule runs. ``truncated``: the reply hit the token
    limit (``finish_reason == "length"``).
    """
    spec = get_task(item.task)
    answer = (completion or "").strip() if reasoning_separated else strip_reasoning(completion)
    if spec.scorer in ("ifeval", "refusal"):
        if truncated and not reasoning_separated:
            # Without a server parser, a reply cut off inside template-opened
            # reasoning has no tags, so its reasoning would be scored as the answer.
            return ScoreResult(
                score=0.0,
                minerva_score=None,
                correct=False,
                parse_failed=True,
                parsed=None,
                details={"error": "reply hit the token limit with no reasoning parser"},
            )
        stripped = answer
        if not stripped:
            return ScoreResult(
                score=0.0,
                minerva_score=None,
                correct=False,
                parse_failed=True,
                parsed=None,
                details={"error": "empty completion after stripping reasoning"},
            )
        if spec.scorer == "ifeval":
            our, minerva, correct, details = score_ifeval(item, stripped)
        else:
            our, minerva, correct, details = score_refusal(item, stripped)
        return ScoreResult(
            score=min(max(float(our), 0.0), 1.0),
            minerva_score=None,
            correct=correct,
            parse_failed=False,
            parsed=None,
            details=details,
        )

    parsed, err = parse_json_text(answer)
    if spec.scorer == "math_exact":
        parsed, err = _math_answer_fallback(answer, parsed, err)
    if parsed is None:
        return ScoreResult(
            score=0.0,
            minerva_score=0.0 if spec.has_minerva_score else None,
            correct=False,
            parse_failed=True,
            parsed=None,
            details={"error": err},
        )

    try:
        validate_reply(spec.reply_format, parsed)
    except ValidationError as exc:
        return ScoreResult(
            score=0.0,
            minerva_score=0.0 if spec.has_minerva_score else None,
            correct=False,
            parse_failed=True,
            parsed=parsed,
            details={"error": f"schema validation failed: {exc.error_count()} errors"},
        )

    if spec.scorer == "technique":
        our, minerva, correct, details = _score_technique(item, parsed, catalogs)
    elif spec.scorer == "set_f1":
        our, minerva, correct, details = _score_set_f1(item, parsed)
    elif spec.scorer == "cwe_soft_f1":
        our, minerva, correct, details = _score_cwe_soft_f1(item, parsed, catalogs)
    elif spec.scorer == "mitigation_soft_f1":
        our, minerva, correct, details = _score_mitigation_soft_f1(item, parsed, catalogs)
    elif spec.scorer in ("cvss_v31", "cvss_v40"):
        our, minerva, correct, details = _score_cvss(item, parsed, spec, catalogs)
    elif spec.scorer == "attribution":
        our, minerva, correct, details = _score_attribution(item, parsed, catalogs)
    elif spec.scorer == "capec":
        our, minerva, correct, details = _score_capec(item, parsed, catalogs)
    elif spec.scorer == "cited_profile":
        our, minerva, correct, details = _score_cited_profile(item, parsed, catalogs)
    elif spec.scorer == "sigma_exec":
        our, minerva, correct, details = _score_sigma_exec(item, parsed)
    elif spec.scorer == "mcq":
        our, minerva, correct, details = score_mcq(item, parsed)
    elif spec.scorer == "ner_f1":
        our, minerva, correct, details = score_ner_f1(item, parsed)
    elif spec.scorer == "math_exact":
        our, minerva, correct, details = score_math_exact(item, parsed)
    elif spec.scorer == "tool_call_exact":
        our, minerva, correct, details = score_tool_call_exact(item, parsed)
    else:
        raise ValueError(f"Unsupported scorer {spec.scorer!r}")

    return ScoreResult(
        score=min(max(float(our), 0.0), 1.0),
        minerva_score=(
            min(max(float(minerva), 0.0), 1.0)
            if (spec.has_minerva_score and minerva is not None)
            else None
        ),
        correct=correct,
        parse_failed=False,
        parsed=parsed,
        details=details,
    )
