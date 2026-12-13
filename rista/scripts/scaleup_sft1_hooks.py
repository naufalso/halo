"""SFT Stage 1 hooks for sources that are not built yet: t20 NER gold rows (AZERG, CyNER),
Tier-1/2 structured QA, and AnnoCTR.

Each hook takes a path (glob allowed) and is skipped, with a note in the report, when nothing
matches. A file may hold frozen items (id, task, prompt, answer: each becomes one gold row,
reply checked against the prompt's reply format) or ready Stage 1 rows (messages ...).
Licences: AZERG Apache-2.0, CyNER MIT, Tier-1 US government work or the source's open licence,
Tier-2 rows are synthesized facts (source_tier tier2_synthesized), AnnoCTR CC-BY-SA-4.0.
AnnoCTR rows never enter sft_stage1.jsonl: the builder writes them to their own file
(sft_stage1_annoctr_cc_by_sa.jsonl) so they can be published in a separate CC-BY-SA-4.0 config.
"""

from __future__ import annotations

import collections
import glob
import json

from scaleup_sft1_common import gold_row

LICENSES = {
    "t20_azerg": "Apache-2.0",
    "t20_cyner": "MIT",
    "tier1_qa": "US government work or the source's open licence (Tier-1 policy)",
    "tier2_qa": "synthesized facts, no vendor prose (Tier-2 policy)",
    "annoctr": "CC-BY-SA-4.0 (separate output file and Hub config)",
}


def load(pattern: str | None, source: str, limit: int | None = None) -> tuple[list[dict], dict]:
    """Rows of one hook, or [] with status "skipped" when the pattern is empty or matches nothing."""
    if not pattern:
        return [], {"status": "skipped", "reason": "no path given"}
    files = sorted(glob.glob(pattern))
    if not files:
        return [], {"status": "skipped", "reason": f"no file matches {pattern}"}
    rows, stats = [], collections.Counter()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                if limit is not None and len(rows) >= limit:
                    break
                r = json.loads(ln)
                if "messages" in r:
                    r.setdefault("reasoning_effort", "off")
                    rows.append(r)
                    stats["ready_rows"] += 1
                else:
                    try:
                        rows.append(gold_row(r, source=source))
                        stats["items_to_gold_rows"] += 1
                    except ValueError:
                        stats["items_reply_format_mismatch"] += 1
    return rows, {"status": "loaded", "files": files, **dict(stats)}
