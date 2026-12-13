"""Review sheets for people (user decision 2): export to .xlsx and .csv, and read them back.

Input: review rows in the common format (``<track>/review/review_rows.jsonl``):
``item_id, task, subset, source_excerpt, question, votes [{voter, model_id, answer, evidence}],
majority_label, agreement, label_source, anchor`` and optionally ``wc_flag`` (White Circle),
``extra_columns`` (names of extra empty reviewer columns, for example ``actor_name_leak``) and
``anchor_columns`` (the blind columns of an anchor row; default ``["blind_label"]``).

Output in ``<track>/review/<build>/`` (never overwritten):
- ``review_<track>.xlsx`` with the sheet ``review`` (non-anchor items, votes, majority, empty
  ``reviewer, decision, corrected_label, note`` and extra columns) and the sheet
  ``anchor_blind`` (anchor items: excerpt and question only, no votes or majority, then empty
  ``reviewer``, the blind columns, ``note``). Frozen header row, wrapped text, column widths and a
  list validation (accept, correct, reject) on ``decision``;
- ``review_<track>.csv`` and ``review_<track>_anchors.csv`` with the same columns (UTF-8 with a
  byte order mark so spreadsheet programs read it as UTF-8).

The xlsx is written with openpyxl (pinned 3.1.5 with et_xmlfile 2.0.0, installed in
``outputs/benchmark_scaleup/pylib``, added to sys.path only here) and opened again with openpyxl
as a check. Reading back needs only the standard library (``read_xlsx``). Everything else in
the kit imports without openpyxl.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

PYLIB = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/pylib")
MAX_CELL = 32000
CUT_NOTE = " [cut at 32000 characters]"
DECISIONS = ("accept", "correct", "reject")
BASE_COLUMNS = ["item_id", "task", "task_name", "subset", "source_excerpt", "question"]
# Readable task names for sheets and reports (user request, Dec 10).
TASK_NAMES = {
    "t01": "CVE→Technique", "t02": "CVE→Primary impact", "t03": "CVE→Secondary impact", "t04": "CVE→CWE",
    "t05": "CVSS v3.1", "t06": "CVSS v4.0", "t07": "KQL→Technique", "t08": "SPL→Technique",
    "t09": "Atomic→Technique", "t12": "Procedure→Technique", "t13": "Procedure→Tactics",
    "t14": "Procedure→Mitigations", "t15": "Attribution", "t16": "CAPEC example→Pattern", "t17": "CAPEC→CWE",
    "t18": "Actor profile", "t19": "Sigma rule writing", "t20": "CTI NER", "t21": "Cyber MCQ",
}


def task_name(row: dict) -> str:
    return row.get("task_name") or TASK_NAMES.get(str(row.get("task") or ""), "")
REVIEWER_COLUMNS = ["reviewer", "decision", "corrected_label", "note"]
_ILLEGAL_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")
_FORMULA_START = ("=", "+", "-", "@")
WIDTHS = {"item_id": 22, "task": 7, "task_name": 22, "subset": 16, "source_excerpt": 80, "question": 50, "majority_label": 28,
          "agreement": 11, "label_source": 18, "wc_flag": 10, "regate_flag": 30, "reviewer": 14, "decision": 11,
          "corrected_label": 28, "note": 40}


def _openpyxl():
    try:
        import openpyxl
    except ImportError:
        if str(PYLIB) not in sys.path and PYLIB.exists():
            sys.path.append(str(PYLIB))
    import openpyxl

    return openpyxl


def clean_text(value: Any) -> str:
    """Cell text: JSON for non-strings, characters XML 1.0 forbids removed, cut at 32,000."""
    if value is None:
        s = ""
    elif isinstance(value, str):
        s = value
    elif isinstance(value, bool):
        s = "true" if value else "false"
    else:
        s = json.dumps(value, ensure_ascii=False, sort_keys=True)
    s = _ILLEGAL_XML.sub("", s)
    if len(s) > MAX_CELL:
        s = s[: MAX_CELL - len(CUT_NOTE)] + CUT_NOTE
    return s


def evidence_text(evidence: list[dict] | str | None) -> str:
    if isinstance(evidence, str):  # Track A rows hold one quoted span
        return evidence
    return "\n".join(f"{e.get('kind')}: {e.get('text')}" for e in (evidence or []) if isinstance(e, dict))


def _union(rows: list[dict], key: str, default: list[str] | None = None) -> list[str]:
    out: list[str] = []
    for r in rows:
        for c in r.get(key) or default or []:
            if c not in out:
                out.append(c)
    return out


def review_columns(rows: list[dict]) -> tuple[list[str], list[str]]:
    voters = sorted({v["voter"] for r in rows for v in r.get("votes") or []})
    cols = list(BASE_COLUMNS)
    for v in voters:
        cols += [f"{v}_model_id", f"{v}_answer", f"{v}_evidence"]
    cols += ["majority_label", "agreement", "label_source"]
    if any("wc_flag" in r for r in rows):
        cols.append("wc_flag")
    if any("regate_flag" in r for r in rows):
        cols.append("regate_flag")
    reserved = set(cols) | set(REVIEWER_COLUMNS)
    extra = [c for c in _union(rows, "extra_columns") if c not in reserved]
    return cols + REVIEWER_COLUMNS + extra, voters


def anchor_columns(rows: list[dict]) -> list[str]:
    blind = [c for c in _union(rows, "anchor_columns", ["blind_label"]) if c not in BASE_COLUMNS + ["reviewer", "note"]]
    info = ["regate_flag"] if any("regate_flag" in r for r in rows) else []
    return BASE_COLUMNS + info + ["reviewer"] + (blind or ["blind_label"]) + ["note"]


def review_cells(r: dict, cols: list[str]) -> dict[str, str]:
    d = {c: "" for c in cols}
    for c in BASE_COLUMNS:
        d[c] = clean_text(task_name(r) if c == "task_name" else r.get(c))
    for v in r.get("votes") or []:
        d[f"{v['voter']}_model_id"] = clean_text(v.get("model_id"))
        d[f"{v['voter']}_answer"] = clean_text(v.get("answer"))
        d[f"{v['voter']}_evidence"] = clean_text(evidence_text(v.get("evidence")))
    for c in ("majority_label", "agreement", "label_source", "wc_flag", "regate_flag"):
        if c in d:
            d[c] = clean_text(r.get(c))
    return d


def anchor_cells(r: dict, cols: list[str]) -> dict[str, str]:
    d = {c: "" for c in cols}
    for c in BASE_COLUMNS:
        d[c] = clean_text(task_name(r) if c == "task_name" else r.get(c))
    if "regate_flag" in d:
        d["regate_flag"] = clean_text(r.get("regate_flag"))
    return d


def csv_escape(s: str) -> str:
    """A leading = + - @ would make a spreadsheet read the cell as a formula: prefix a quote
    (``csv_unescape`` removes it)."""
    return "'" + s if s.startswith(_FORMULA_START) else s


def csv_unescape(s: str) -> str:
    return s[1:] if s.startswith("'") and s[1:2] in _FORMULA_START else s


def write_csv(path: Path, cols: list[str], cells: list[dict[str, str]]) -> None:
    with open(path, "x", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for d in cells:
            w.writerow([csv_escape(d[c]) for c in cols])


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [{k: csv_unescape(v or "") for k, v in row.items()} for row in csv.DictReader(fh)]


def _width(c: str) -> int:
    if c in WIDTHS:
        return WIDTHS[c]
    if c.endswith("_evidence"):
        return 50
    if c.endswith("_answer"):
        return 36
    if c.endswith("_model_id"):
        return 18
    return 16


def _fill_sheet(ws, cols: list[str], cells: list[dict[str, str]], decision_list: bool) -> None:
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    ws.append(cols)
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    wrap = Alignment(wrap_text=True, vertical="top")
    for i, d in enumerate(cells, start=2):
        for j, c in enumerate(cols, start=1):
            cell = ws.cell(row=i, column=j)
            if d[c]:
                cell.value = d[c]
                cell.data_type = "s"  # text, never a formula
            cell.alignment = wrap
    for j, c in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = _width(c)
    ws.freeze_panes = "A2"
    if decision_list and "decision" in cols:
        col = get_column_letter(cols.index("decision") + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(DECISIONS) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="decision", error="Use accept, correct or reject.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{max(len(cells) + 1, 2) + 500}")


def export_review(rows: list[dict] | str | Path, track_dir: str | Path, build: str, track: str) -> dict:
    """Write the xlsx and both csv files for one build; refuses to overwrite."""
    from cybercti.benchlabel.votes import read_jsonl

    rows = read_jsonl(Path(rows)) if isinstance(rows, (str, Path)) else list(rows)
    ids = [r["item_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("review rows repeat an item_id")
    out = Path(track_dir) / "review" / build
    paths = {"xlsx": out / f"review_{track}.xlsx", "csv": out / f"review_{track}.csv",
             "anchors_csv": out / f"review_{track}_anchors.csv"}
    for p in paths.values():
        if p.exists():
            raise FileExistsError(f"{p} exists; use a new build name")
    out.mkdir(parents=True, exist_ok=True)
    review = [r for r in rows if not r.get("anchor")]
    anchors = [r for r in rows if r.get("anchor")]
    rcols, _ = review_columns(review)
    acols = anchor_columns(anchors)
    rcells = [review_cells(r, rcols) for r in review]
    acells = [anchor_cells(r, acols) for r in anchors]
    write_csv(paths["csv"], rcols, rcells)
    write_csv(paths["anchors_csv"], acols, acells)
    openpyxl = _openpyxl()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "review"
    _fill_sheet(ws, rcols, rcells, decision_list=True)
    _fill_sheet(wb.create_sheet("anchor_blind"), acols, acells, decision_list=False)
    tmp = paths["xlsx"].with_name(paths["xlsx"].name + ".partial")
    wb.save(tmp)
    tmp.rename(paths["xlsx"])
    # check: open again with openpyxl and compare the cells
    wb2 = openpyxl.load_workbook(paths["xlsx"], read_only=True)
    check = {}
    for name, cols, cells in (("review", rcols, rcells), ("anchor_blind", acols, acells)):
        got = [[("" if v is None else str(v)) for v in row] for row in wb2[name].iter_rows(values_only=True)]
        want = [cols] + [[d[c] for c in cols] for d in cells]
        if got != want:
            raise RuntimeError(f"{paths['xlsx']}: sheet {name} does not read back as written")
        check[name] = len(cells)
    wb2.close()
    return {**{k: str(v) for k, v in paths.items()}, "review_rows": len(review), "anchor_rows": len(anchors),
            "review_columns": rcols, "anchor_columns": acols, "openpyxl_check": check,
            "openpyxl_version": openpyxl.__version__}


# ------------------------------------------------------------------ standard-library xlsx reader

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
       "pr": "http://schemas.openxmlformats.org/package/2006/relationships"}


def _col_index(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + (ord(ch) - 64)
    return n - 1


def _text_of(el) -> str:
    return "".join(t.text or "" for t in el.iter(f"{{{_NS['m']}}}t"))


def read_xlsx(path: str | Path, sheet: str) -> list[dict[str, str]]:
    """Rows of one sheet as dicts keyed by the header row, read with zipfile and ElementTree
    (shared and inline strings, numbers and booleans as text)."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = None
        for s in wb.iter(f"{{{_NS['m']}}}sheet"):
            if s.get("name") == sheet:
                rid = s.get(f"{{{_NS['r']}}}id")
                for rel in rels.iter(f"{{{_NS['pr']}}}Relationship"):
                    if rel.get("Id") == rid:
                        target = rel.get("Target")
        if target is None:
            raise KeyError(f"{path} has no sheet {sheet!r}")
        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [_text_of(si) for si in sst.iter(f"{{{_NS['m']}}}si")]
        ws = ET.fromstring(z.read(target))
    grid: list[list[str]] = []
    for row in ws.iter(f"{{{_NS['m']}}}row"):
        vals: dict[int, str] = {}
        for c in row.iter(f"{{{_NS['m']}}}c"):
            t = c.get("t")
            v = c.find(f"{{{_NS['m']}}}v")
            if t == "s" and v is not None:
                val = shared[int(v.text)]
            elif t == "inlineStr":
                is_ = c.find(f"{{{_NS['m']}}}is")
                val = _text_of(is_) if is_ is not None else ""
            elif t == "b" and v is not None:
                val = "true" if v.text == "1" else "false"
            else:
                val = v.text if v is not None and v.text is not None else ""
            vals[_col_index(c.get("r"))] = val
        width = max(vals) + 1 if vals else 0
        grid.append([vals.get(i, "") for i in range(width)])
    if not grid:
        return []
    header = grid[0]
    out = []
    for g in grid[1:]:
        if not any(x.strip() for x in g):
            continue
        out.append({h: (g[i] if i < len(g) else "") for i, h in enumerate(header) if h})
    return out
