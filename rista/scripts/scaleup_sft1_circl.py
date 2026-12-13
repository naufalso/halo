"""SFT Stage 1 source: CIRCL/vulnerability-attack-techniques (train split, cleaned), t01 to
t03-style rows.

Licence: CC-BY-4.0 (dataset card); the CTID mappings it carries are Apache-2.0 and the
descriptions CC-BY-4.0 (CIRCL/vulnerability-scores). The GPLv3 column techniques_derived
was removed at download (scripts/scaleup_fetch_hf.py) and is never read.

What the data is: CTID CVE-to-ATT&CK analyst labels (attack_to_cve, "ctid_cve", ATT&CK v9
era; Mappings Explorer KEV mappings, "ctid_kev", ATT&CK 16.1) remapped to ATT&CK 19.1: per
CVE the exploitation techniques (t01), primary impact (t02) and secondary impact (t03). It
is the same source Stage 3 builds t01 to t03 from, so the consensus label of a (CVE, mapping
type) is the CTID label itself.

Rule used here: a (CVE, task) pair gives a row only when Stage 3 has no item of that task
for the CVE in any split (otherwise the label is already a gold row, held out or reserved),
the CVE is not held out or reserved, its NVD record is published before the cutoff and the
split rule keys it train, the label comes from attack_to_cve only (KEV mapping releases
carry no date in this dataset, so a KEV label cannot be shown to predate the cutoff), the
task has exactly one technique (t01 to t03 ask for one ID; a choice among several would be
arbitrary), and every technique, the primary impact of t03 included, is active in ATT&CK
17.1 (19.1 remaps such as T1562 to T1685 are post-cutoff IDs). The prompt is the Stage 3
prompt of the task (NVD description with ATT&CK IDs removed, as t01 to t03 build it). Every
skipped pair is counted by reason, and for CVEs with a t0x train item the report counts
whether CIRCL agrees with the Stage 3 gold.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from scaleup_sft1_common import label_row, msg

from cybercti.data.nvd import strip_technique_ids, user_prompt
from cybercti.schema import canonical_answer_json

LICENSES = {"circl_vulnerability_attack_techniques": "CC-BY-4.0 (CIRCL card); CTID mappings Apache-2.0; "
                                                     "CVE Terms of Use for NVD text"}
FIELDS = {"t01": "exploitation_techniques", "t02": "primary_impact", "t03": "secondary_impact"}


def active_techniques(pre_bundle: Path) -> set[str]:
    objs = json.loads(pre_bundle.read_text(encoding="utf-8"))["objects"]
    out = set()
    for o in objs:
        if o.get("type") == "attack-pattern" and not (o.get("revoked") or o.get("x_mitre_deprecated")):
            for ref in o.get("external_references") or []:
                if ref.get("source_name") == "mitre-attack" and str(ref.get("external_id", "")).startswith("T"):
                    out.add(str(ref["external_id"]).upper())
    return out


def build(path: Path, *, corpus, ctx, status, gold_answer, templates, blocked_cves, pre_bundle, cutoff, limit=None,
          **_) -> tuple[list[dict], dict]:
    active = active_techniques(pre_bundle)
    names = corpus.resolver.names
    stats: collections.Counter = collections.Counter()
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        recs = [json.loads(ln) for ln in fh if ln.strip()]
    for r in recs:
        cve = str(r["id"]).upper()
        for task, field in FIELDS.items():
            if limit is not None and len(rows) >= limit:
                break
            labels = [str(t).upper() for t in r.get(field) or []]
            if not labels:
                continue
            stats[f"{task}_labels"] += 1
            split = status.get(cve, {}).get(task)
            if split:
                stats[f"{task}_skip_stage3_item_{split}"] += 1
                if split == "train" and (task, cve) in gold_answer:
                    g = json.loads(gold_answer[(task, cve)])["technique"]
                    stats[f"{task}_train_gold_in_circl_labels" if g in labels else f"{task}_train_gold_not_in_circl_labels"] += 1
                continue
            if cve in blocked_cves:
                stats[f"{task}_skip_held_out_or_reserved_cve"] += 1
                continue
            rec = corpus.nvd.records.get(cve)
            if rec is None:
                stats[f"{task}_skip_not_in_nvd_fetch"] += 1
                continue
            if rec.published >= cutoff or ctx.split_for(cve, rec.published) != "train":
                stats[f"{task}_skip_post_cutoff_or_not_train_split"] += 1
                continue
            if r.get("label_sources") != ["ctid_cve"]:
                stats[f"{task}_skip_kev_label_undated"] += 1
                continue
            if len(labels) != 1:
                stats[f"{task}_skip_several_techniques"] += 1
                continue
            primary = [str(t).upper() for t in r.get("primary_impact") or []]
            if task == "t03":
                shown = set(primary) | {t.split(".", 1)[0] for t in primary}
                if not primary or labels[0] in shown:
                    stats[f"{task}_skip_no_primary_or_secondary_equals_primary"] += 1
                    continue
            if not set(labels + (primary if task == "t03" else [])) <= active:
                stats[f"{task}_skip_technique_not_in_17.1"] += 1
                continue
            system, question, fmt = templates[task]
            extra = ""
            if task == "t03":
                extra = "Primary impact technique(s): " + "; ".join(f"{t} ({names.get(t, t)})" for t in primary)
            user = user_prompt(cve, strip_technique_ids(rec.description), question, fmt, extra)
            rows.append(label_row([msg("system", system), msg("user", user),
                                   msg("assistant", canonical_answer_json({"technique": labels[0]}))],
                                  f"circl_{task}:{cve}", task, "circl_ctid_labels", 0))
            stats[f"{task}_rows"] += 1
    return rows, {"counts": dict(sorted(stats.items())), "licenses": LICENSES}
