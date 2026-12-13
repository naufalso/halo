"""CVSS v3.1 and CVSS v4.0 vector parsing, base scoring, and metric credit."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

_CVSS4_KEY_VALUE_RE = re.compile(r'"([012]{6})"\s*:\s*([0-9]+(?:\.[0-9]+)?)')

# Official FIRST CVSS v3.1 metric definitions and weights.
_CVSS31_METRIC_ORDER: dict[str, tuple[str, ...]] = {
    "AV": ("N", "A", "L", "P"),
    "AC": ("L", "H"),
    "PR": ("N", "L", "H"),
    "UI": ("N", "R"),
    "S": ("U", "C"),
    "C": ("H", "L", "N"),
    "I": ("H", "L", "N"),
    "A": ("H", "L", "N"),
    "E": ("X", "U", "P", "F", "H"),
    "RL": ("X", "O", "T", "W", "U"),
    "RC": ("X", "U", "R", "C"),
    "CR": ("X", "L", "M", "H"),
    "IR": ("X", "L", "M", "H"),
    "AR": ("X", "L", "M", "H"),
    "MAV": ("X", "N", "A", "L", "P"),
    "MAC": ("X", "L", "H"),
    "MPR": ("X", "N", "L", "H"),
    "MUI": ("X", "N", "R"),
    "MS": ("X", "U", "C"),
    "MC": ("X", "N", "L", "H"),
    "MI": ("X", "N", "L", "H"),
    "MA": ("X", "N", "L", "H"),
}
_CVSS31_BASE_REQUIRED = ("AV", "AC", "PR", "UI", "S", "C", "I", "A")
_CVSS31_ORDERED_SCALES: dict[str, tuple[str, ...]] = {
    "AV": ("N", "A", "L", "P"),
    "PR": ("N", "L", "H"),
    "C": ("N", "L", "H"),
    "I": ("N", "L", "H"),
    "A": ("N", "L", "H"),
}
_CVSS31_CIA_METRICS = ("C", "I", "A")
_CVSS31_NON_CIA_METRICS = ("AV", "AC", "PR", "UI", "S")

# Official FIRST CVSS v4.0 metric definitions (from metrics.js).
_CVSS40_METRIC_ORDER: dict[str, tuple[str, ...]] = {
    "AV": ("N", "A", "L", "P"),
    "AC": ("L", "H"),
    "AT": ("N", "P"),
    "PR": ("N", "L", "H"),
    "UI": ("N", "P", "A"),
    "VC": ("H", "L", "N"),
    "VI": ("H", "L", "N"),
    "VA": ("H", "L", "N"),
    "SC": ("H", "L", "N"),
    "SI": ("H", "L", "N"),
    "SA": ("H", "L", "N"),
    "E": ("X", "A", "P", "U"),
    "CR": ("X", "H", "M", "L"),
    "IR": ("X", "H", "M", "L"),
    "AR": ("X", "H", "M", "L"),
    "MAV": ("X", "N", "A", "L", "P"),
    "MAC": ("X", "L", "H"),
    "MAT": ("X", "N", "P"),
    "MPR": ("X", "N", "L", "H"),
    "MUI": ("X", "N", "P", "A"),
    "MVC": ("X", "H", "L", "N"),
    "MVI": ("X", "H", "L", "N"),
    "MVA": ("X", "H", "L", "N"),
    "MSC": ("X", "H", "L", "N"),
    "MSI": ("X", "S", "H", "L", "N"),
    "MSA": ("X", "S", "H", "L", "N"),
    "S": ("X", "N", "P"),
    "AU": ("X", "N", "Y"),
    "R": ("X", "A", "U", "I"),
    "V": ("X", "D", "C"),
    "RE": ("X", "L", "M", "H"),
    "U": ("X", "Clear", "Green", "Amber", "Red"),
}
_CVSS40_BASE_REQUIRED = ("AV", "AC", "AT", "PR", "UI", "VC", "VI", "VA", "SC", "SI", "SA")
_CVSS40_ORDERED_SCALES: dict[str, tuple[str, ...]] = {
    "AV": ("N", "A", "L", "P"),
    "PR": ("N", "L", "H"),
    "UI": ("N", "P", "A"),
    "VC": ("N", "L", "H"),
    "VI": ("N", "L", "H"),
    "VA": ("N", "L", "H"),
    "SC": ("N", "L", "H"),
    "SI": ("N", "L", "H"),
    "SA": ("N", "L", "H"),
}
_CVSS40_CIA_METRICS = ("VC", "VI", "VA", "SC", "SI", "SA")
_CVSS40_NON_CIA_METRICS = ("AV", "AC", "AT", "PR", "UI")

# CVSS v3.1 numeric weights.
_V31_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}
_V31_AC = {"L": 0.77, "H": 0.44}
_V31_PR_U = {"N": 0.85, "L": 0.62, "H": 0.27}
_V31_PR_C = {"N": 0.85, "L": 0.68, "H": 0.5}
_V31_UI = {"N": 0.85, "R": 0.62}
_V31_CIA = {"N": 0.0, "L": 0.22, "H": 0.56}

# CVSS v4.0 MacroVector lookup constants (FIRST BSD-2-Clause reference).
_V40_MAX_COMPOSED = {
    "eq1": {
        "0": ("AV:N/PR:N/UI:N/",),
        "1": ("AV:A/PR:N/UI:N/", "AV:N/PR:L/UI:N/", "AV:N/PR:N/UI:P/"),
        "2": ("AV:P/PR:N/UI:N/", "AV:A/PR:L/UI:P/"),
    },
    "eq2": {
        "0": ("AC:L/AT:N/",),
        "1": ("AC:H/AT:N/", "AC:L/AT:P/"),
    },
    "eq3": {
        "0": {
            "0": ("VC:H/VI:H/VA:H/CR:H/IR:H/AR:H/",),
            "1": (
                "VC:H/VI:H/VA:L/CR:M/IR:M/AR:H/",
                "VC:H/VI:H/VA:H/CR:M/IR:M/AR:M/",
            ),
        },
        "1": {
            "0": (
                "VC:L/VI:H/VA:H/CR:H/IR:H/AR:H/",
                "VC:H/VI:L/VA:H/CR:H/IR:H/AR:H/",
            ),
            "1": (
                "VC:L/VI:H/VA:L/CR:H/IR:M/AR:H/",
                "VC:L/VI:H/VA:H/CR:H/IR:M/AR:M/",
                "VC:H/VI:L/VA:H/CR:M/IR:H/AR:M/",
                "VC:H/VI:L/VA:L/CR:M/IR:H/AR:H/",
                "VC:L/VI:L/VA:H/CR:H/IR:H/AR:M/",
            ),
        },
        "2": {
            "1": ("VC:L/VI:L/VA:L/CR:H/IR:H/AR:H/",),
        },
    },
    "eq4": {
        "0": ("SC:H/SI:S/SA:S/",),
        "1": ("SC:H/SI:H/SA:H/",),
        "2": ("SC:L/SI:L/SA:L/",),
    },
    "eq5": {
        "0": ("E:A/",),
        "1": ("E:P/",),
        "2": ("E:U/",),
    },
}

_V40_MAX_SEVERITY = {
    "eq1": {0: 1, 1: 4, 2: 5},
    "eq2": {0: 1, 1: 2},
    "eq3eq6": {0: {0: 7, 1: 6}, 1: {0: 8, 1: 8}, 2: {1: 10}},
    "eq4": {0: 6, 1: 5, 2: 4},
    "eq5": {0: 1, 1: 1, 2: 1},
}

_V40_LEVELS: dict[str, dict[str, float]] = {
    "AV": {"N": 0.0, "A": 0.1, "L": 0.2, "P": 0.3},
    "PR": {"N": 0.0, "L": 0.1, "H": 0.2},
    "UI": {"N": 0.0, "P": 0.1, "A": 0.2},
    "AC": {"L": 0.0, "H": 0.1},
    "AT": {"N": 0.0, "P": 0.1},
    "VC": {"H": 0.0, "L": 0.1, "N": 0.2},
    "VI": {"H": 0.0, "L": 0.1, "N": 0.2},
    "VA": {"H": 0.0, "L": 0.1, "N": 0.2},
    "SC": {"H": 0.1, "L": 0.2, "N": 0.3},
    "SI": {"S": 0.0, "H": 0.1, "L": 0.2, "N": 0.3},
    "SA": {"S": 0.0, "H": 0.1, "L": 0.2, "N": 0.3},
    "CR": {"H": 0.0, "M": 0.1, "L": 0.2},
    "IR": {"H": 0.0, "M": 0.1, "L": 0.2},
    "AR": {"H": 0.0, "M": 0.1, "L": 0.2},
}

# Embedded copy of FIRST cvss_lookup.js (270 macrovectors) so v4.0 scoring works
# identically with or without external files on disk.
DEFAULT_CVSS4_LOOKUP: dict[str, float] = {
    "000000": 10.0, "000001": 9.9, "000010": 9.8, "000011": 9.5, "000020": 9.5, "000021": 9.2,
    "000100": 10.0, "000101": 9.6, "000110": 9.3, "000111": 8.7, "000120": 9.1, "000121": 8.1,
    "000200": 9.3, "000201": 9.0, "000210": 8.9, "000211": 8.0, "000220": 8.1, "000221": 6.8,
    "001000": 9.8, "001001": 9.5, "001010": 9.5, "001011": 9.2, "001020": 9.0, "001021": 8.4,
    "001100": 9.3, "001101": 9.2, "001110": 8.9, "001111": 8.1, "001120": 8.1, "001121": 6.5,
    "001200": 8.8, "001201": 8.0, "001210": 7.8, "001211": 7.0, "001220": 6.9, "001221": 4.8,
    "002001": 9.2, "002011": 8.2, "002021": 7.2, "002101": 7.9, "002111": 6.9, "002121": 5.0,
    "002201": 6.9, "002211": 5.5, "002221": 2.7, "010000": 9.9, "010001": 9.7, "010010": 9.5,
    "010011": 9.2, "010020": 9.2, "010021": 8.5, "010100": 9.5, "010101": 9.1, "010110": 9.0,
    "010111": 8.3, "010120": 8.4, "010121": 7.1, "010200": 9.2, "010201": 8.1, "010210": 8.2,
    "010211": 7.1, "010220": 7.2, "010221": 5.3, "011000": 9.5, "011001": 9.3, "011010": 9.2,
    "011011": 8.5, "011020": 8.5, "011021": 7.3, "011100": 9.2, "011101": 8.2, "011110": 8.0,
    "011111": 7.2, "011120": 7.0, "011121": 5.9, "011200": 8.4, "011201": 7.0, "011210": 7.1,
    "011211": 5.2, "011220": 5.0, "011221": 3.0, "012001": 8.6, "012011": 7.5, "012021": 5.2,
    "012101": 7.1, "012111": 5.2, "012121": 2.9, "012201": 6.3, "012211": 2.9, "012221": 1.7,
    "100000": 9.8, "100001": 9.5, "100010": 9.4, "100011": 8.7, "100020": 9.1, "100021": 8.1,
    "100100": 9.4, "100101": 8.9, "100110": 8.6, "100111": 7.4, "100120": 7.7, "100121": 6.4,
    "100200": 8.7, "100201": 7.5, "100210": 7.4, "100211": 6.3, "100220": 6.3, "100221": 4.9,
    "101000": 9.4, "101001": 8.9, "101010": 8.8, "101011": 7.7, "101020": 7.6, "101021": 6.7,
    "101100": 8.6, "101101": 7.6, "101110": 7.4, "101111": 5.8, "101120": 5.9, "101121": 5.0,
    "101200": 7.2, "101201": 5.7, "101210": 5.7, "101211": 5.2, "101220": 5.2, "101221": 2.5,
    "102001": 8.3, "102011": 7.0, "102021": 5.4, "102101": 6.5, "102111": 5.8, "102121": 2.6,
    "102201": 5.3, "102211": 2.1, "102221": 1.3, "110000": 9.5, "110001": 9.0, "110010": 8.8,
    "110011": 7.6, "110020": 7.6, "110021": 7.0, "110100": 9.0, "110101": 7.7, "110110": 7.5,
    "110111": 6.2, "110120": 6.1, "110121": 5.3, "110200": 7.7, "110201": 6.6, "110210": 6.8,
    "110211": 5.9, "110220": 5.2, "110221": 3.0, "111000": 8.9, "111001": 7.8, "111010": 7.6,
    "111011": 6.7, "111020": 6.2, "111021": 5.8, "111100": 7.4, "111101": 5.9, "111110": 5.7,
    "111111": 5.7, "111120": 4.7, "111121": 2.3, "111200": 6.1, "111201": 5.2, "111210": 5.7,
    "111211": 2.9, "111220": 2.4, "111221": 1.6, "112001": 7.1, "112011": 5.9, "112021": 3.0,
    "112101": 5.8, "112111": 2.6, "112121": 1.5, "112201": 2.3, "112211": 1.3, "112221": 0.6,
    "200000": 9.3, "200001": 8.7, "200010": 8.6, "200011": 7.2, "200020": 7.5, "200021": 5.8,
    "200100": 8.6, "200101": 7.4, "200110": 7.4, "200111": 6.1, "200120": 5.6, "200121": 3.4,
    "200200": 7.0, "200201": 5.4, "200210": 5.2, "200211": 4.0, "200220": 4.0, "200221": 2.2,
    "201000": 8.5, "201001": 7.5, "201010": 7.4, "201011": 5.5, "201020": 6.2, "201021": 5.1,
    "201100": 7.2, "201101": 5.7, "201110": 5.5, "201111": 4.1, "201120": 4.6, "201121": 1.9,
    "201200": 5.3, "201201": 3.6, "201210": 3.4, "201211": 1.9, "201220": 1.9, "201221": 0.8,
    "202001": 6.4, "202011": 5.1, "202021": 2.0, "202101": 4.7, "202111": 2.1, "202121": 1.1,
    "202201": 2.4, "202211": 0.9, "202221": 0.4, "210000": 8.8, "210001": 7.5, "210010": 7.3,
    "210011": 5.3, "210020": 6.0, "210021": 5.0, "210100": 7.3, "210101": 5.5, "210110": 5.9,
    "210111": 4.0, "210120": 4.1, "210121": 2.0, "210200": 5.4, "210201": 4.3, "210210": 4.5,
    "210211": 2.2, "210220": 2.0, "210221": 1.1, "211000": 7.5, "211001": 5.5, "211010": 5.8,
    "211011": 4.5, "211020": 4.0, "211021": 2.1, "211100": 6.1, "211101": 5.1, "211110": 4.8,
    "211111": 1.8, "211120": 2.0, "211121": 0.9, "211200": 4.6, "211201": 1.8, "211210": 1.7,
    "211211": 0.7, "211220": 0.8, "211221": 0.2, "212001": 5.3, "212011": 2.4, "212021": 1.4,
    "212101": 2.4, "212111": 1.2, "212121": 0.5, "212201": 1.0, "212211": 0.3, "212221": 0.1,
}


@dataclass(frozen=True)
class CvssVector:
    """Validated CVSS v3.1 or v4.0 vector and its computed base score."""

    version: str
    raw: str
    metrics: dict[str, str]
    base_score: float


def load_cvss4_lookup(path: str | Path) -> dict[str, float]:
    """Parse ``cvssLookup_global`` from FIRST's ``cvss_lookup.js`` file."""
    text = Path(path).read_text(encoding="utf-8")
    entries = {m.group(1): float(m.group(2)) for m in _CVSS4_KEY_VALUE_RE.finditer(text)}
    if len(entries) != len(DEFAULT_CVSS4_LOOKUP):
        # Fallback if formatted as plain JSON.
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items()}
        except json.JSONDecodeError:
            pass
    if not entries:
        raise ValueError(f"Could not parse CVSS v4.0 lookup table from {path}")
    return entries


def _parse_metrics(
    vector: str,
    prefix: str,
    allowed_order: dict[str, tuple[str, ...]],
    required: tuple[str, ...],
) -> dict[str, str] | None:
    text = vector.strip()
    if not text.startswith(prefix):
        return None
    parts = text[len(prefix) :].split("/")
    if not parts or any(not p for p in parts):
        return None

    order_index = {name: idx for idx, name in enumerate(allowed_order)}
    metrics: dict[str, str] = {}
    last_idx = -1
    for part in parts:
        if ":" not in part:
            return None
        key, val = part.split(":", 1)
        if key not in allowed_order or key in metrics:
            return None
        idx = order_index[key]
        if idx < last_idx:
            return None
        last_idx = idx
        if val not in allowed_order[key]:
            return None
        metrics[key] = val

    if any(req not in metrics for req in required):
        return None
    return metrics


def _roundup_v31(value: float) -> float:
    """FIRST CVSS v3.1 Appendix A integer roundup to 1 decimal place."""
    int_input = round(value * 100000)
    if int_input % 10000 == 0:
        return int_input / 100000.0
    return (math.floor(int_input / 10000) + 1) / 10.0


def cvss31_base_score(metrics: dict[str, str]) -> float:
    """Compute the official FIRST CVSS v3.1 Base Score."""
    scope = metrics["S"]
    isc_base = 1.0 - (
        (1.0 - _V31_CIA[metrics["C"]])
        * (1.0 - _V31_CIA[metrics["I"]])
        * (1.0 - _V31_CIA[metrics["A"]])
    )
    if scope == "U":
        impact = 6.42 * isc_base
    else:
        impact = 7.52 * (isc_base - 0.029) - 3.25 * ((isc_base - 0.02) ** 15)

    if impact <= 0.0:
        return 0.0

    pr_table = _V31_PR_U if scope == "U" else _V31_PR_C
    exploitability = (
        8.22
        * _V31_AV[metrics["AV"]]
        * _V31_AC[metrics["AC"]]
        * pr_table[metrics["PR"]]
        * _V31_UI[metrics["UI"]]
    )
    if scope == "U":
        return _roundup_v31(min(impact + exploitability, 10.0))
    return _roundup_v31(min(1.08 * (impact + exploitability), 10.0))


def _effective_v40_metric(metrics: dict[str, str], metric: str) -> str:
    val = metrics.get(metric, "X")
    if metric == "E" and val == "X":
        return "A"
    if metric in ("CR", "IR", "AR") and val == "X":
        return "H"
    mod_val = metrics.get("M" + metric)
    if mod_val is not None and mod_val != "X":
        return mod_val
    return val


def _v40_macrovector(metrics: dict[str, str]) -> str:
    def eff(name: str) -> str:
        return _effective_v40_metric(metrics, name)

    av, pr, ui = eff("AV"), eff("PR"), eff("UI")
    if av == "N" and pr == "N" and ui == "N":
        eq1 = "0"
    elif (av == "N" or pr == "N" or ui == "N") and av != "P":
        eq1 = "1"
    else:
        eq1 = "2"

    ac, at = eff("AC"), eff("AT")
    eq2 = "0" if (ac == "L" and at == "N") else "1"

    vc, vi, va = eff("VC"), eff("VI"), eff("VA")
    if vc == "H" and vi == "H":
        eq3 = "0"
    elif vc == "H" or vi == "H" or va == "H":
        eq3 = "1"
    else:
        eq3 = "2"

    sc, si, sa = eff("SC"), eff("SI"), eff("SA")
    msi, msa = eff("MSI"), eff("MSA")
    if msi == "S" or msa == "S":
        eq4 = "0"
    elif sc == "H" or si == "H" or sa == "H":
        eq4 = "1"
    else:
        eq4 = "2"

    e = eff("E")
    eq5 = {"A": "0", "P": "1", "U": "2"}[e]

    cr, ir, ar = eff("CR"), eff("IR"), eff("AR")
    if (cr == "H" and vc == "H") or (ir == "H" and vi == "H") or (ar == "H" and va == "H"):
        eq6 = "0"
    else:
        eq6 = "1"

    return f"{eq1}{eq2}{eq3}{eq4}{eq5}{eq6}"


def _extract_max_metric(metric: str, max_vector: str) -> str:
    token = f"{metric}:"
    start = max_vector.index(token) + len(token)
    end = max_vector.find("/", start)
    return max_vector[start:end] if end != -1 else max_vector[start:]


def _round_half_up_one_decimal(value: float) -> float:
    clamped = min(max(value, 0.0), 10.0)
    rounded = Decimal(str(round(clamped, 10))).quantize(
        Decimal("0.1"),
        rounding=ROUND_HALF_UP,
    )
    return float(rounded)


def cvss40_base_score(
    metrics: dict[str, str],
    *,
    lookup: dict[str, float] | None = None,
) -> float:
    """Compute the official FIRST CVSS v4.0 score using MacroVector interpolation."""
    table = lookup if lookup is not None else DEFAULT_CVSS4_LOOKUP
    if all(_effective_v40_metric(metrics, m) == "N" for m in _CVSS40_CIA_METRICS):
        return 0.0

    mv = _v40_macrovector(metrics)
    value = table[mv]
    eq1, eq2, eq3, eq4, eq5, eq6 = (int(ch) for ch in mv)

    eq1_next = f"{eq1 + 1}{eq2}{eq3}{eq4}{eq5}{eq6}"
    eq2_next = f"{eq1}{eq2 + 1}{eq3}{eq4}{eq5}{eq6}"
    eq4_next = f"{eq1}{eq2}{eq3}{eq4 + 1}{eq5}{eq6}"
    eq5_next = f"{eq1}{eq2}{eq3}{eq4}{eq5 + 1}{eq6}"

    score_eq1_next = table.get(eq1_next)
    score_eq2_next = table.get(eq2_next)
    score_eq4_next = table.get(eq4_next)
    score_eq5_next = table.get(eq5_next)

    if eq3 == 0 and eq6 == 0:
        left = table.get(f"{eq1}{eq2}{eq3}{eq4}{eq5}{eq6 + 1}")
        right = table.get(f"{eq1}{eq2}{eq3 + 1}{eq4}{eq5}{eq6}")
        if left is not None and right is not None:
            score_eq3eq6_next = max(right, left)
        else:
            score_eq3eq6_next = left if left is not None else right
    elif (eq3 == 1 and eq6 == 1) or (eq3 == 0 and eq6 == 1):
        score_eq3eq6_next = table.get(f"{eq1}{eq2}{eq3 + 1}{eq4}{eq5}{eq6}")
    elif eq3 == 1 and eq6 == 0:
        score_eq3eq6_next = table.get(f"{eq1}{eq2}{eq3}{eq4}{eq5}{eq6 + 1}")
    else:
        score_eq3eq6_next = table.get(f"{eq1}{eq2}{eq3 + 1}{eq4}{eq5}{eq6 + 1}")

    eq1_maxes = _V40_MAX_COMPOSED["eq1"][mv[0]]
    eq2_maxes = _V40_MAX_COMPOSED["eq2"][mv[1]]
    eq3_eq6_maxes = _V40_MAX_COMPOSED["eq3"][mv[2]][mv[5]]
    eq4_maxes = _V40_MAX_COMPOSED["eq4"][mv[3]]
    eq5_maxes = _V40_MAX_COMPOSED["eq5"][mv[4]]

    chosen_distances: dict[str, float] | None = None
    for m1 in eq1_maxes:
        for m2 in eq2_maxes:
            for m36 in eq3_eq6_maxes:
                for m4 in eq4_maxes:
                    for m5 in eq5_maxes:
                        max_vec = m1 + m2 + m36 + m4 + m5
                        distances: dict[str, float] = {}
                        valid = True
                        for key, level_map in _V40_LEVELS.items():
                            diff = level_map[_effective_v40_metric(metrics, key)] - level_map[
                                _extract_max_metric(key, max_vec)
                            ]
                            if diff < 0:
                                valid = False
                                break
                            distances[key] = diff
                        if valid:
                            chosen_distances = distances
                            break
                    if chosen_distances is not None:
                        break
                if chosen_distances is not None:
                    break
            if chosen_distances is not None:
                break
        if chosen_distances is not None:
            break

    if chosen_distances is None:
        raise ValueError(f"No matching max vector for macrovector {mv}")

    dist_eq1 = chosen_distances["AV"] + chosen_distances["PR"] + chosen_distances["UI"]
    dist_eq2 = chosen_distances["AC"] + chosen_distances["AT"]
    dist_eq36 = (
        chosen_distances["VC"]
        + chosen_distances["VI"]
        + chosen_distances["VA"]
        + chosen_distances["CR"]
        + chosen_distances["IR"]
        + chosen_distances["AR"]
    )
    dist_eq4 = chosen_distances["SC"] + chosen_distances["SI"] + chosen_distances["SA"]

    step = 0.1
    terms: list[tuple[float | None, float, float]] = [
        (score_eq1_next, dist_eq1, _V40_MAX_SEVERITY["eq1"][eq1] * step),
        (score_eq2_next, dist_eq2, _V40_MAX_SEVERITY["eq2"][eq2] * step),
        (score_eq3eq6_next, dist_eq36, _V40_MAX_SEVERITY["eq3eq6"][eq3][eq6] * step),
        (score_eq4_next, dist_eq4, _V40_MAX_SEVERITY["eq4"][eq4] * step),
        (score_eq5_next, 0.0, 1.0),
    ]

    n_existing = 0
    total_norm = 0.0
    for next_score, cur_dist, max_dist in terms:
        if next_score is None:
            continue
        n_existing += 1
        avail = value - next_score
        total_norm += avail * (cur_dist / max_dist)

    mean_distance = (total_norm / n_existing) if n_existing > 0 else 0.0
    return _round_half_up_one_decimal(value - mean_distance)


def parse_cvss31(vector: str) -> CvssVector | None:
    """Parse and score a CVSS v3.1 vector string; return None if invalid."""
    metrics = _parse_metrics(
        vector,
        "CVSS:3.1/",
        _CVSS31_METRIC_ORDER,
        _CVSS31_BASE_REQUIRED,
    )
    if metrics is None:
        return None
    return CvssVector(
        version="3.1",
        raw=vector.strip(),
        metrics=metrics,
        base_score=cvss31_base_score(metrics),
    )


def parse_cvss40(
    vector: str,
    *,
    lookup: dict[str, float] | None = None,
) -> CvssVector | None:
    """Parse and score a CVSS v4.0 vector string; return None if invalid."""
    metrics = _parse_metrics(
        vector,
        "CVSS:4.0/",
        _CVSS40_METRIC_ORDER,
        _CVSS40_BASE_REQUIRED,
    )
    if metrics is None:
        return None
    return CvssVector(
        version="4.0",
        raw=vector.strip(),
        metrics=metrics,
        base_score=cvss40_base_score(metrics, lookup=lookup),
    )


def _single_metric_credit(
    pred_val: str,
    gold_val: str,
    scale: tuple[str, ...] | None,
) -> float:
    if pred_val == gold_val:
        return 1.0
    if scale is not None and abs(scale.index(pred_val) - scale.index(gold_val)) == 1:
        return 0.5
    return 0.0


def cvss_metric_credit(pred: CvssVector, gold: CvssVector) -> float:
    """Compute metric credit in [0, 1] per docs/03_rewards.md (50% CIA, 50% non-CIA)."""
    if pred.version != gold.version:
        raise ValueError(f"Version mismatch: {pred.version} vs {gold.version}")
    if pred.version == "3.1":
        cia_keys = _CVSS31_CIA_METRICS
        non_cia_keys = _CVSS31_NON_CIA_METRICS
        scales = _CVSS31_ORDERED_SCALES
    elif pred.version == "4.0":
        cia_keys = _CVSS40_CIA_METRICS
        non_cia_keys = _CVSS40_NON_CIA_METRICS
        scales = _CVSS40_ORDERED_SCALES
    else:
        raise ValueError(f"Unsupported CVSS version: {pred.version}")

    cia_avg = sum(
        _single_metric_credit(pred.metrics[k], gold.metrics[k], scales.get(k))
        for k in cia_keys
    ) / len(cia_keys)
    non_cia_avg = sum(
        _single_metric_credit(pred.metrics[k], gold.metrics[k], scales.get(k))
        for k in non_cia_keys
    ) / len(non_cia_keys)
    return 0.5 * cia_avg + 0.5 * non_cia_avg
