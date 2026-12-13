"""SFT Stage 1 source: general replay rows (data/raw/scaleup/general/sft_stage1_general_replay.jsonl).

Licence: NVIDIA Open Model License (nvidia/Nemotron-Cascade-2-SFT-Data, approved in
docs/decisions.md, "Data scale-up v2 policy"); each row's own ``license`` field is counted in
the report. The 60,000 rows were drawn, think-stripped and filtered by
scripts/scaleup_fetch_hf.py. Content is kept exactly as is; only the shape changes to the
Stage 1 row format (reasoning null on every turn, reasoning_effort "off", task
"general_<domain>"). Rows not marked thinking "off" are rejected and counted.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

from scaleup_sft1_common import label_row, msg

LICENSES = {"nemotron_cascade_2_sft": "NVIDIA Open Model License (nvidia-open-model-license)"}


def convert(r: dict) -> dict:
    msgs = [msg(m["role"], m["content"]) for m in r["messages"]]
    return label_row(msgs, str(r["id"]), f"general_{r.get('domain') or 'unknown'}", str(r.get("source") or "general"), 0)


def build(path: Path, limit: int | None = None) -> tuple[list[dict], dict]:
    rows, stats = [], collections.Counter()
    lic, data, roles = collections.Counter(), collections.Counter(), collections.Counter()
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            if limit is not None and len(rows) >= limit:
                break
            r = json.loads(ln)
            stats["read"] += 1
            if r.get("thinking") != "off":
                stats[f"rejected_thinking_{r.get('thinking')}"] += 1
                continue
            msgs = r.get("messages") or []
            if not msgs or any(set(m) != {"role", "content"} or not isinstance(m.get("content"), str) for m in msgs):
                # convert keeps role and content only; any other key (tool_calls and the like)
                # would be lost, so such rows are rejected and counted, not changed.
                stats["rejected_message_keys_or_content_type"] += 1
                continue
            if any("<think>" in m["content"] or "</think>" in m["content"] for m in msgs):
                stats["rejected_think_tag_in_content"] += 1
                continue
            lic[str(r.get("license"))] += 1
            data[str(r.get("dataset"))] += 1
            roles[",".join(m["role"] for m in r["messages"])[:60]] += 1
            rows.append(convert(r))
    return rows, {"counts": dict(stats), "row_licenses": dict(lic), "datasets": dict(data),
                  "role_sequences_top": dict(roles.most_common(12)), "licenses": LICENSES}
