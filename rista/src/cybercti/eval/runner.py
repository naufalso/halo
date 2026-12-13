"""Unified OpenAI-compatible evaluation runner, 3-seed aggregator, and offline rescorer."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import BadRequestError, OpenAI

from cybercti.catalogs import DEFAULT_CATALOG_DIR, CatalogBundle, catalog_files
from cybercti.provenance import code_fingerprint, git_info
from cybercti.schema import Item, load_items
from cybercti.scoring import ScoreResult, score
from cybercti.tasks import get_task

DEFAULT_BENCHMARK_DIR = Path("data/processed/benchmarks")
# The OpenAI client retries timeouts, 408/409/429 and 5xx with exponential backoff.
API_MAX_RETRIES = 5
# A dead server or wrong model name fails every call; stop instead of turning the
# whole benchmark into error rows.
API_MAX_CONSECUTIVE_ERRORS = 20
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Scorers that give different scores without these catalogs (parent/sub-technique,
# CWE distance, CAPEC parent/child, group aliases). A run that needs one fails
# instead of silently scoring without it. CVSS 4.0 has a built-in lookup table.
SCORER_CATALOGS: dict[str, tuple[str, ...]] = {
    "technique": ("attack",),
    "mitigation_soft_f1": ("attack",),
    "attribution": ("attack",),
    "cited_profile": ("attack",),
    "cwe_soft_f1": ("cwe",),
    "capec": ("capec",),
}
# Catalogs a scorer uses when present, falling back to a built-in table otherwise.
SCORER_OPTIONAL_CATALOGS: dict[str, tuple[str, ...]] = {"cvss_v40": ("cvss4",)}
ACTOR_BENCHMARKS = (
    "t18_test",
    "ctibench_taa",
    "ctibench_ate",
    "athenabench_taa",
    "athenabench_ate",
)
FULL_CTI_BENCHMARKS = (
    *ACTOR_BENCHMARKS,
    "ctibench_mcq",
    "ctibench_rcm",
    "ctibench_vsp",
    "athenabench_ckt",
    "athenabench_rcm",
    "athenabench_vsp",
    "athenabench_rms",
    "cybermetric_500",
    "redsage_cti",
    "sigmahq_t10_test",
    "sigmahq_t11_test",
    "annoctr_ner",
    "aptner_ner",
    "cyner_ner",
    "azerg_ner",
    "cticonnect_ata",
    "cticonnect_atd",
    "cticonnect_rcm",
    "cticonnect_vca",
    "cticonnect_esd",
    "cti_realm",
)
GENERAL_SAFETY_BENCHMARKS = (
    "ifeval",
    "mmlu_pro",
    "math500",
    "bfcl",
    "refusal_set",
)
BENCHMARK_SUITES: dict[str, tuple[str, ...]] = {
    "actor": ACTOR_BENCHMARKS,
    "full_cti": FULL_CTI_BENCHMARKS,
    "general_safety": GENERAL_SAFETY_BENCHMARKS,
    "all": (*FULL_CTI_BENCHMARKS, *GENERAL_SAFETY_BENCHMARKS),
}


def resolve_benchmark_paths(
    benchmark_arg: str,
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> list[Path]:
    """Resolve ``--benchmark`` tokens (suite names, benchmark names, or JSONL paths)."""
    tokens = [tok.strip() for tok in benchmark_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("No benchmarks specified")

    expanded: list[str] = []
    for tok in tokens:
        if tok in BENCHMARK_SUITES:
            expanded.extend(BENCHMARK_SUITES[tok])
        else:
            expanded.append(tok)

    paths: list[Path] = []
    seen: set[Path] = set()
    for entry in expanded:
        raw_path = Path(entry)
        if raw_path.exists() or entry.endswith(".jsonl") or "/" in entry:
            resolved = raw_path
        else:
            cand = benchmark_dir / f"{entry}.jsonl"
            alt = benchmark_dir / f"{entry}_test.jsonl"
            resolved = cand if cand.exists() or not alt.exists() else alt
        if not resolved.exists():
            raise FileNotFoundError(f"Benchmark file not found: {resolved}")
        if resolved not in seen:
            seen.add(resolved)
            paths.append(resolved)
    return paths


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_min_item_date(min_item_date: str | None) -> None:
    """Accept only YYYY-MM-DD so the string comparison with meta.date is a date comparison."""
    if min_item_date is None:
        return
    if not _ISO_DATE_RE.match(min_item_date):
        raise ValueError(f"--min-item-date must be YYYY-MM-DD, got {min_item_date!r}")
    datetime.date.fromisoformat(min_item_date)  # rejects 2025-13-01


def _catalog_records(catalog_dir: Path, items: list[Item]) -> dict[str, dict[str, Any]]:
    """Fail on a missing catalog the run needs; record path and sha256 of each catalog."""
    files = catalog_files(catalog_dir)
    scorers = {get_task(it.task).scorer for it in items}
    needed = sorted({name for sc in scorers for name in SCORER_CATALOGS.get(sc, ())})
    optional = {name for sc in scorers for name in SCORER_OPTIONAL_CATALOGS.get(sc, ())}
    missing = [str(files[name]) for name in needed if not files[name].exists()]
    if missing:
        raise FileNotFoundError(
            f"Catalogs needed by these benchmarks are missing: {missing}. "
            "Run scripts/download_catalogs.py or pass --catalog-dir."
        )
    return {
        name: {
            "path": str(path),
            "sha256": _sha256_file(path) if path.exists() else None,
            "used_by_run": name in needed or (name in optional and path.exists()),
            "builtin_fallback": name in optional and not path.exists(),
        }
        for name, path in files.items()
    }


def _passes_min_date(item: Item, min_item_date: str | None) -> bool:
    if min_item_date is None or item.meta.date is None:
        return True
    return str(item.meta.date) >= min_item_date


@dataclass(frozen=True)
class ChatReply:
    """One API reply: the answer text plus what the server reported about it.

    ``reasoning`` is the server's separated reasoning (vLLM/SGLang
    ``--reasoning-parser``), or None when the server did not separate it.
    ``finish_reason`` is ``"length"`` when the reply hit ``--max-tokens``.
    ``usage`` holds what the server reported about tokens and spend (prompt, completion
    and reasoning tokens, and ``cost`` in USD when the API bills per request, as the
    HF Inference and OpenRouter routers do), or None when it reported none.
    ``provider`` is the backend that served the request, when a router names it.
    """

    content: str
    reasoning: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    provider: str | None = None


def _reply_fields(reply: ChatReply | None) -> dict[str, Any]:
    return {
        "completion": reply.content if reply else "",
        "reasoning": reply.reasoning if reply else None,
        "finish_reason": reply.finish_reason if reply else None,
        "usage": reply.usage if reply else None,
        "provider": reply.provider if reply else None,
    }


def _scored_row(
    item: Item,
    seed: int,
    sample_idx: int,
    reply: ChatReply,
    res: ScoreResult,
) -> dict[str, Any]:
    return {
        "id": item.id,
        "task": item.task,
        "split": item.split,
        "seed": seed,
        "sample_idx": sample_idx,
        **_reply_fields(reply),
        "score": res.score,
        "minerva_score": res.minerva_score,
        "correct": res.correct,
        "parse_failed": res.parse_failed,
        "api_error": None,
        "scorer_error": None,
        "details": res.details,
    }


def _failed_row(
    item: Item,
    seed: int,
    sample_idx: int,
    *,
    reply: ChatReply | None = None,
    api_error: str | None = None,
    scorer_error: str | None = None,
) -> dict[str, Any]:
    """Row that scores 0 and stays in the total: a failed API call or a scorer crash."""
    return {
        "id": item.id,
        "task": item.task,
        "split": item.split,
        "seed": seed,
        "sample_idx": sample_idx,
        **_reply_fields(reply),
        "score": 0.0,
        "minerva_score": 0.0 if get_task(item.task).has_minerva_score else None,
        "correct": False,
        "parse_failed": False,
        "api_error": api_error,
        "scorer_error": scorer_error,
        "details": {},
    }


def _score_row(
    item: Item,
    seed: int,
    sample_idx: int,
    reply: ChatReply,
    catalogs: CatalogBundle,
) -> dict[str, Any]:
    """Score one reply. A scorer exception becomes a failed row, not a crashed run."""
    try:
        res = score(
            item,
            reply.content,
            catalogs=catalogs,
            reasoning_separated=reply.reasoning is not None,
            truncated=reply.finish_reason == "length",
        )
    except Exception as exc:  # noqa: BLE001 - a scorer bug must not lose the whole run
        err = f"{type(exc).__name__}: {exc}"
        return _failed_row(item, seed, sample_idx, reply=reply, scorer_error=err)
    return _scored_row(item, seed, sample_idx, reply, res)


def _reply_from_record(rec: dict[str, Any]) -> ChatReply:
    """Rebuild a reply from a predictions row; old rows lack the server fields."""
    reasoning = rec.get("reasoning")
    finish_reason = rec.get("finish_reason")
    return ChatReply(
        content=str(rec["completion"]),
        reasoning=None if reasoning is None else str(reasoning),
        finish_reason=None if finish_reason is None else str(finish_reason),
        usage=rec.get("usage") or None,
        provider=rec.get("provider"),
    )


def _extract_message_content(response: Any) -> str:
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif hasattr(part, "text"):
                parts.append(str(part.text))
        return "".join(parts)
    return "" if content is None else str(content)


def _extract_reasoning(message: Any) -> str | None:
    """Reasoning the server separated from the answer, or None.

    vLLM and SGLang with ``--reasoning-parser`` return it as ``reasoning_content``
    (newer vLLM versions as ``reasoning``); the OpenAI client keeps such extra
    fields as attributes.
    """
    for field in ("reasoning_content", "reasoning"):
        value = getattr(message, field, None)
        if isinstance(value, str):
            return value
    return None

_CTX_ERR = re.compile(r"maximum context length is (\d+) tokens.*?(?:prompt contains at least|input tokens:?|has) (\d+)", re.S)


def _call_chat_completion(
    client: OpenAI,
    *,
    model: str,
    item: Item,
    temperature: float,
    max_tokens: int,
    seed: int,
    extra_body: dict[str, Any] | None = None,
) -> ChatReply:
    messages = [{"role": msg.role, "content": msg.content} for msg in item.prompt]
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            extra_body=extra_body,
        )
    except BadRequestError as exc:
        # Opt-in (CYBERCTI_CLAMP_TO_CONTEXT=1), for models served at their native context limit:
        # retry once with max_tokens = limit - prompt; a prompt that alone exceeds the limit stays a failure.
        m = _CTX_ERR.search(str(exc)) if os.environ.get("CYBERCTI_CLAMP_TO_CONTEXT") == "1" else None
        room = int(m.group(1)) - int(m.group(2)) if m else 0
        if room < 1:
            raise
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=min(max_tokens, room),
            seed=seed,
            extra_body=extra_body,
        )
    choice = response.choices[0]
    return ChatReply(
        content=_extract_message_content(response),
        reasoning=_extract_reasoning(choice.message),
        finish_reason=choice.finish_reason,
        usage=_extract_usage(getattr(response, "usage", None)),
        provider=_extract_provider(response),
    )


def _extra_field(obj: Any, key: str) -> Any:
    """A field the OpenAI client does not model, kept in pydantic ``model_extra``."""
    value = getattr(obj, key, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(key)
    return value


def _extract_provider(response: Any) -> str | None:
    provider = _extra_field(response, "provider")
    return provider if isinstance(provider, str) and provider else None


def _extract_usage(usage: Any) -> dict[str, Any] | None:
    """Tokens and cost from an OpenAI-style ``usage`` object; None if the server sent none."""
    if usage is None:
        return None
    out: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, int):
            out[key] = value
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    if isinstance(reasoning, int):
        out["reasoning_tokens"] = reasoning
    cost = _extra_field(usage, "cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        out["cost"] = float(cost)
    return out or None


USAGE_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cost")


def _merge_counts(counts: list[dict[str, int]]) -> dict[str, int]:
    merged: dict[str, int] = defaultdict(int)
    for c in counts:
        for key, value in c.items():
            merged[key] += int(value)
    return dict(sorted(merged.items()))


def _usage_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum reported token counts; a key no row reported stays None."""
    totals: dict[str, Any] = {"usage_rows": 0}
    for key in USAGE_KEYS:
        totals[key] = None
    for row in rows:
        usage = row.get("usage")
        if not usage:
            continue
        totals["usage_rows"] += 1
        for key in USAGE_KEYS:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = (totals[key] or 0) + value
    providers: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("provider"):
            providers[str(row["provider"])] += 1
    totals["providers"] = dict(sorted(providers.items()))
    return totals


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)

    summary: dict[str, dict[str, Any]] = {}
    for task_id, task_rows in [*sorted(by_task.items()), ("ALL", rows)]:
        total = len(task_rows)
        correct = sum(1 for r in task_rows if r["correct"])
        parse_failures = sum(1 for r in task_rows if r["parse_failed"])
        api_errors = sum(1 for r in task_rows if r.get("api_error"))
        scorer_errors = sum(1 for r in task_rows if r.get("scorer_error"))
        truncated = sum(1 for r in task_rows if r.get("finish_reason") == "length")
        our_mean = (sum(float(r["score"]) for r in task_rows) / total) if total else 0.0
        minerva_vals = [
            float(r["minerva_score"]) for r in task_rows if r["minerva_score"] is not None
        ]
        minerva_mean = (sum(minerva_vals) / len(minerva_vals)) if minerva_vals else None

        by_item: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in task_rows:
            by_item[(str(r["id"]), str(r["task"]))].append(r)

        max_samples = max((len(v) for v in by_item.values()), default=0)
        mixed_rate: float | None = None
        minerva_mixed_rate: float | None = None
        pass_at_k: float | None = None
        if max_samples > 1 and by_item:
            mixed_count = sum(
                1
                for grp in by_item.values()
                if len({round(float(x["score"]), 6) for x in grp}) > 1
            )
            minerva_groups = [
                [float(x["minerva_score"]) for x in grp if x["minerva_score"] is not None]
                for grp in by_item.values()
            ]
            minerva_nonempty = [g for g in minerva_groups if len(g) > 1]
            if minerva_nonempty:
                minerva_mixed_count = sum(
                    1 for g in minerva_nonempty if len({round(v, 6) for v in g}) > 1
                )
                minerva_mixed_rate = minerva_mixed_count / len(minerva_nonempty)
            pass_count = sum(
                1 for grp in by_item.values() if any(bool(x["correct"]) for x in grp)
            )
            mixed_rate = mixed_count / len(by_item)
            pass_at_k = pass_count / len(by_item)

        summary[task_id] = {
            "correct": correct,
            "total": total,
            "parse_failures": parse_failures,
            "api_errors": api_errors,
            "scorer_errors": scorer_errors,
            "truncated": truncated,
            "our_score": our_mean,
            "minerva_score": minerva_mean,
            "mixed_group_rate": mixed_rate,
            "minerva_mixed_group_rate": minerva_mixed_rate,
            "pass_at_k": pass_at_k,
            **_usage_totals(task_rows),
        }
    return summary


def _mean_and_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean_val = sum(values) / len(values)
    std_val = statistics.stdev(values) if len(values) >= 2 else 0.0
    return mean_val, std_val


def _aggregate_seeds(
    per_seed: dict[int, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    task_ids: list[str] = []
    for seed_map in per_seed.values():
        for tid in seed_map:
            if tid not in task_ids:
                task_ids.append(tid)

    ordered = sorted(t for t in task_ids if t != "ALL")
    if "ALL" in task_ids:
        ordered.append("ALL")

    aggregated: dict[str, dict[str, Any]] = {}
    for tid in ordered:
        entries = [per_seed[s][tid] for s in sorted(per_seed) if tid in per_seed[s]]
        correct_sum = sum(int(e["correct"]) for e in entries)
        total_sum = sum(int(e["total"]) for e in entries)
        pf_sum = sum(int(e["parse_failures"]) for e in entries)
        api_err_sum = sum(int(e.get("api_errors", 0)) for e in entries)
        scorer_err_sum = sum(int(e.get("scorer_errors", 0)) for e in entries)
        truncated_sum = sum(int(e.get("truncated", 0)) for e in entries)
        our_mean, our_std = _mean_and_std([float(e["our_score"]) for e in entries])

        minerva_entries = [
            float(e["minerva_score"]) for e in entries if e["minerva_score"] is not None
        ]
        if minerva_entries:
            min_mean, min_std = _mean_and_std(minerva_entries)
        else:
            min_mean, min_std = None, None

        mixed_vals = [
            float(e["mixed_group_rate"])
            for e in entries
            if e["mixed_group_rate"] is not None
        ]
        minerva_mixed_vals = [
            float(e["minerva_mixed_group_rate"])
            for e in entries
            if e["minerva_mixed_group_rate"] is not None
        ]
        pass_vals = [
            float(e["pass_at_k"]) for e in entries if e["pass_at_k"] is not None
        ]

        aggregated[tid] = {
            "correct": correct_sum,
            "total": total_sum,
            "parse_failures": pf_sum,
            "api_errors": api_err_sum,
            "scorer_errors": scorer_err_sum,
            "truncated": truncated_sum,
            "our_score_mean": our_mean,
            "our_score_std": our_std,
            "minerva_score_mean": min_mean,
            "minerva_score_std": min_std,
            "mixed_group_rate": (sum(mixed_vals) / len(mixed_vals)) if mixed_vals else None,
            "minerva_mixed_group_rate": (
                (sum(minerva_mixed_vals) / len(minerva_mixed_vals))
                if minerva_mixed_vals
                else None
            ),
            "pass_at_k": (sum(pass_vals) / len(pass_vals)) if pass_vals else None,
            "usage_rows": sum(int(e.get("usage_rows", 0)) for e in entries),
            "providers": _merge_counts([e.get("providers") or {} for e in entries]),
            **{
                key: (
                    sum(e[key] for e in entries if e.get(key) is not None)
                    if any(e.get(key) is not None for e in entries)
                    else None
                )
                for key in USAGE_KEYS
            },
        }
    return aggregated


def _render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        f"# Eval Summary: {summary['model']}",
        "",
        f"- Git commit at start: `{summary['git_commit']}` (dirty: `{summary['git_dirty']}`)"
        + (
            f"; changed during the run, at end: `{summary['git_commit_at_end']}` "
            f"(dirty: `{summary['git_dirty_at_end']}`)"
            if summary.get("git_changed_during_run")
            else ""
        ),
        f"- Seeds: `{summary['seeds']}`",
        f"- Samples per item: `{summary['config']['n_samples']}`",
        "",
        (
            "| Task | Correct/Total | Parse Failures | API Errors | Scorer Errors | Truncated "
            "| Our Score | Minerva Score |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tid, stats in summary["aggregated"].items():
        our_str = f"{stats['our_score_mean']:.4f} +/- {stats['our_score_std']:.4f}"
        if stats["minerva_score_mean"] is not None:
            min_str = (
                f"{stats['minerva_score_mean']:.4f} +/- {stats['minerva_score_std']:.4f}"
            )
        else:
            min_str = "N/A"
        lines.append(
            f"| {tid} | {stats['correct']}/{stats['total']} | "
            f"{stats['parse_failures']} | {stats['api_errors']} | {stats['scorer_errors']} | "
            f"{stats['truncated']} | {our_str} | {min_str} |"
        )
    lines.append("")
    lines += [
        "## Tokens reported by the server",
        "",
        (
            "| Task | Rows with usage | Prompt | Completion | Reasoning | Cost (USD) "
            "| Completion per row | Providers |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tid, stats in summary["aggregated"].items():
        n_usage = stats.get("usage_rows", 0)
        comp = stats.get("completion_tokens")
        per_row = f"{comp / n_usage:.0f}" if comp is not None and n_usage else "N/A"
        cells = [
            "N/A"
            if stats.get(k) is None
            else (f"{stats[k]:.4f}" if k == "cost" else str(stats[k]))
            for k in USAGE_KEYS
        ]
        providers = ", ".join(f"{p}: {n}" for p, n in (stats.get("providers") or {}).items())
        lines.append(
            f"| {tid} | {n_usage} | {' | '.join(cells)} | {per_row} | {providers or 'N/A'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _write_summary_files(
    output_dir: Path,
    *,
    model: str,
    config: dict[str, Any],
    dataset_records: list[dict[str, Any]],
    catalog_records: dict[str, dict[str, Any]],
    seeds: list[int],
    per_seed_rows: dict[int, list[dict[str, Any]]],
    git_at_start: tuple[str, bool] | None = None,
    fingerprint_at_start: str | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed, rows in per_seed_rows.items():
        pred_path = output_dir / f"predictions_seed{seed}.jsonl"
        with pred_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False))
                handle.write("\n")
        # The complete file replaces the crash-safety copy written during the run.
        (output_dir / f"predictions_seed{seed}.jsonl.partial").unlink(missing_ok=True)

    per_seed_summary = {
        seed: _summarize_rows(rows) for seed, rows in sorted(per_seed_rows.items())
    }
    aggregated = _aggregate_seeds(per_seed_summary)
    end_commit, end_dirty = git_info()
    commit, dirty = git_at_start if git_at_start is not None else (end_commit, end_dirty)
    end_fingerprint = code_fingerprint()
    start_fingerprint = fingerprint_at_start if fingerprint_at_start is not None else end_fingerprint
    # A dirty tree can change without HEAD or the dirty flag changing, so compare the
    # uncommitted code too; an unknown fingerprint counts as changed.
    changed = (
        (commit, dirty) != (end_commit, end_dirty)
        or start_fingerprint != end_fingerprint
        or "unknown" in (start_fingerprint, end_fingerprint)
    )
    summary = {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": start_fingerprint,
        "git_code_fingerprint_at_end": end_fingerprint,
        "git_changed_during_run": changed,
        "git_commit_at_end": end_commit,
        "git_dirty_at_end": end_dirty,
        "model": model,
        "config": config,
        "datasets": dataset_records,
        "catalogs": catalog_records,
        "seeds": seeds,
        "per_seed": {str(k): v for k, v in per_seed_summary.items()},
        "aggregated": aggregated,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(
        _render_summary_md(summary),
        encoding="utf-8",
    )
    return summary


def _check_score_only_coverage(
    per_seed_rows: dict[int, list[dict[str, Any]]],
    item_by_key: dict[tuple[str, str], Item],
) -> None:
    """Every seed must cover every kept item with the same number of samples.

    A partial predictions file would otherwise report a mean over the finished
    rows only, which can be higher than the real score.
    """
    samples_per_seed: dict[int, int] = {}
    for seed, rows in sorted(per_seed_rows.items()):
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for row in rows:
            counts[(str(row["id"]), str(row["task"]))] += 1
        missing = [key for key in item_by_key if key not in counts]
        if missing:
            raise ValueError(
                f"seed {seed}: {len(missing)} of {len(item_by_key)} items have no prediction "
                f"(first: {missing[0]}). Rescore with the matching --benchmark set."
            )
        if len(set(counts.values())) > 1:
            raise ValueError(
                f"seed {seed}: items have unequal sample counts {sorted(set(counts.values()))}"
            )
        if counts:
            samples_per_seed[seed] = next(iter(counts.values()))
    if len(set(samples_per_seed.values())) > 1:
        raise ValueError(f"Seeds have different samples per item: {samples_per_seed}")


def run_eval(
    *,
    benchmark_paths: list[Path],
    model: str,
    base_url: str | None,
    api_key: str,
    seeds: list[int],
    temperature: float,
    max_tokens: int,
    concurrency: int,
    n_samples: int,
    catalog_dir: Path,
    output_dir: Path,
    score_only_path: Path | None = None,
    min_item_date: str | None = None,
    require_seeds: bool = False,
    reasoning_parser: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run live OpenAI-compatible evaluation or offline rescoring across seeds.

    In score-only mode with ``require_seeds``, the predictions must hold exactly
    ``seeds``; otherwise the seeds found in the files are used.

    ``min_item_date`` (``YYYY-MM-DD``) drops items whose ``meta.date`` is earlier
    than that date, for example to score only SigmaHQ rules newer than a model's
    training cutoff. Items without a date are kept.
    """
    _check_min_item_date(min_item_date)
    if extra_body is not None:
        if not isinstance(extra_body, dict):
            raise TypeError("extra_body must be a dict")
        clash = sorted(EXTRA_BODY_RESERVED & extra_body.keys())
        if clash:
            raise ValueError(f"extra_body may not set {clash}; pass the matching arguments")
    # Code state at the start: the run executes the code it imported now, not what
    # HEAD points at when the summary is written.
    git_at_start = git_info()
    fingerprint_at_start = code_fingerprint()
    items: list[Item] = []
    excluded_keys: set[tuple[str, str]] = set()
    dataset_records: list[dict[str, Any]] = []
    for path in benchmark_paths:
        loaded = load_items(path, validate_registry=True)
        kept: list[Item] = []
        for it in loaded:
            if _passes_min_date(it, min_item_date):
                kept.append(it)
            else:
                excluded_keys.add((it.id, it.task))
        items.extend(kept)
        dataset_records.append(
            {
                "path": str(path),
                "rows": len(loaded),
                "rows_used": len(kept),
                "sha256": _sha256_file(path),
            }
        )

    catalog_records = _catalog_records(catalog_dir, items)
    catalogs = CatalogBundle.load_default(catalog_dir)
    item_by_key = {(item.id, item.task): item for item in items}

    per_seed_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    if score_only_path is not None:
        pred_files = (
            sorted(score_only_path.glob("predictions_seed*.jsonl"))
            if score_only_path.is_dir()
            else [score_only_path]
        )
        if score_only_path.name.endswith(".partial"):
            raise ValueError(f"{score_only_path} is an unfinished run")
        if score_only_path.is_dir():
            partials = sorted(score_only_path.glob("predictions_seed*.jsonl.partial"))
            if partials:
                # A seed that crashed mid-run would silently drop out of the mean.
                raise ValueError(
                    f"{score_only_path} holds unfinished runs: {[p.name for p in partials]}"
                )
        if not pred_files:
            raise FileNotFoundError(f"No prediction JSONL files found at {score_only_path}")

        seen_rows: set[tuple[int, str, str, int]] = set()
        skipped_by_date = 0
        for pred_file in pred_files:
            lines = [ln for ln in pred_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                # A crashed run can leave an empty file for one seed.
                raise ValueError(f"{pred_file} is empty")
            for raw_line in lines:
                rec = json.loads(raw_line)
                key = (str(rec["id"]), str(rec["task"]))
                if key in excluded_keys:
                    skipped_by_date += 1
                    continue
                if key not in item_by_key:
                    raise ValueError(
                        f"{pred_file}: prediction for id={key[0]!r} task={key[1]!r} is not "
                        "in the --benchmark files"
                    )
                item = item_by_key[key]
                seed_val = int(rec.get("seed", seeds[0]))
                sample_idx = int(rec.get("sample_idx", 0))
                row_key = (seed_val, *key, sample_idx)
                if row_key in seen_rows:
                    raise ValueError(f"{pred_file}: duplicate prediction {row_key}")
                seen_rows.add(row_key)
                api_error = rec.get("api_error")
                if api_error:
                    # A failed API call has no completion to rescore; keep it as a failure.
                    row = _failed_row(
                        item, seed_val, sample_idx, reply=None, api_error=str(api_error)
                    )
                else:
                    # Scorer errors are rescored: the completion is saved, the bug may be fixed.
                    row = _score_row(item, seed_val, sample_idx, _reply_from_record(rec), catalogs)
                per_seed_rows[seed_val].append(row)
        if item_by_key and not per_seed_rows:
            raise ValueError(
                "No prediction matches the kept benchmark items "
                f"({skipped_by_date} rows were dropped by --min-item-date)"
            )
        _check_score_only_coverage(per_seed_rows, item_by_key)
        if require_seeds and sorted(per_seed_rows) != sorted(seeds):
            raise ValueError(f"Predictions hold seeds {sorted(per_seed_rows)}, expected {seeds}")
        actual_seeds = sorted(per_seed_rows.keys())
    else:
        if not base_url:
            raise ValueError("--base-url is required unless --score-only is set")
        # Opt-in per-request timeout in seconds (CYBERCTI_API_TIMEOUT); unset keeps the client default.
        _t = os.environ.get("CYBERCTI_API_TIMEOUT")
        client = OpenAI(base_url=base_url, api_key=api_key, max_retries=API_MAX_RETRIES, **({"timeout": float(_t)} if _t else {}))
        output_dir.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            jobs = [
                (item_idx, sample_idx, item)
                for item_idx, item in enumerate(items)
                for sample_idx in range(n_samples)
            ]
            ordered_rows: dict[tuple[int, int], dict[str, Any]] = {}

            def _run_one(
                item_idx: int,
                sample_idx: int,
                item: Item,
                base_seed: int = seed,
            ) -> tuple[tuple[int, int], dict[str, Any]]:
                call_seed = base_seed * 1000 + sample_idx
                call_kwargs: dict[str, Any] = {}
                if extra_body:
                    call_kwargs["extra_body"] = extra_body
                try:
                    reply = _call_chat_completion(
                        client,
                        model=model,
                        item=item,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        seed=call_seed,
                        **call_kwargs,
                    )
                except Exception as exc:  # noqa: BLE001 - any API failure becomes a failed row
                    err = f"{type(exc).__name__}: {exc}"
                    row = _failed_row(item, base_seed, sample_idx, api_error=err)
                    return (item_idx, sample_idx), row
                row = _score_row(item, base_seed, sample_idx, reply, catalogs)
                return (item_idx, sample_idx), row

            # Rows are appended as they arrive so a crash keeps finished work.
            partial_path = output_dir / f"predictions_seed{seed}.jsonl.partial"
            with (
                partial_path.open("w", encoding="utf-8") as partial,
                ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
            ):
                futures = [pool.submit(_run_one, i, s, it) for i, s, it in jobs]
                consecutive_errors = 0
                try:
                    for fut in as_completed(futures):
                        key, row = fut.result()
                        ordered_rows[key] = row
                        partial.write(json.dumps(row, ensure_ascii=False) + "\n")
                        partial.flush()
                        # Only API failures count: a scorer error keeps its completion,
                        # which score-only mode rescores once the scorer is fixed.
                        consecutive_errors = consecutive_errors + 1 if row["api_error"] else 0
                        if consecutive_errors >= API_MAX_CONSECUTIVE_ERRORS:
                            raise RuntimeError(
                                f"Aborting: {consecutive_errors} consecutive API failures "
                                f"(last: {row['api_error']}). Finished rows are in {partial_path}."
                            )
                except BaseException:
                    # Do not keep calling the API for queued items after a fatal error.
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise

            per_seed_rows[seed] = [ordered_rows[k] for k in sorted(ordered_rows.keys())]
        actual_seeds = seeds

    config = {
        "base_url": base_url,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "n_samples": n_samples,
        "api_max_retries": API_MAX_RETRIES,
        "min_item_date": min_item_date,
        "reasoning_parser": reasoning_parser,
        "extra_body": extra_body,
        "score_only": str(score_only_path) if score_only_path else None,
    }
    return _write_summary_files(
        output_dir,
        model=model,
        config=config,
        dataset_records=dataset_records,
        catalog_records=catalog_records,
        seeds=actual_seeds,
        per_seed_rows=per_seed_rows,
        git_at_start=git_at_start,
        fingerprint_at_start=fingerprint_at_start,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``python -m cybercti.eval``."""
    parser = argparse.ArgumentParser(description="CyberCTI unified benchmark evaluator.")
    parser.add_argument("--benchmark", required=True, help="Benchmark name(s), 'actor', or JSONL")
    parser.add_argument("--model", required=True, help="Model ID served at --base-url")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds (live default 42,43,44). With --score-only, the "
        "predictions must hold exactly these seeds; omit it to use the seeds found.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", type=Path, default=None)
    parser.add_argument(
        "--reasoning-parser",
        default=None,
        help="Reasoning parser the server runs (vLLM/SGLang --reasoning-parser, e.g. qwen3); "
        "recorded in summary.json. Without one, the fallback strip_reasoning rule applies.",
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="JSON object merged into every request body, for example OpenRouter provider "
        'routing: \'{"provider": {"only": ["coreweave"], "allow_fallbacks": false}}\'. '
        "It may not set fields the other flags control. Recorded in summary.json.",
    )
    parser.add_argument(
        "--min-item-date",
        default=None,
        help="Drop items whose meta.date is before this YYYY-MM-DD (undated items are kept)",
    )
    return parser.parse_args(argv)


EXTRA_BODY_RESERVED = frozenset({"model", "messages", "temperature", "max_tokens", "seed", "n"})


def parse_extra_body(raw: str | None) -> dict[str, Any] | None:
    """Parse ``--extra-body``: a JSON object that may not override the explicit flags."""
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--extra-body is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError("--extra-body must be a JSON object")
    clash = sorted(EXTRA_BODY_RESERVED & value.keys())
    if clash:
        raise ValueError(f"--extra-body may not set {clash}; use the matching flags")
    return value or None


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python -m cybercti.eval``."""
    args = parse_args(argv)
    extra_body = parse_extra_body(args.extra_body)
    seeds = [int(s.strip()) for s in (args.seeds or "42,43,44").split(",") if s.strip()]
    benchmark_paths = resolve_benchmark_paths(args.benchmark, benchmark_dir=args.benchmark_dir)
    api_key = os.environ.get(args.api_key_env) or "EMPTY"

    summary = run_eval(
        benchmark_paths=benchmark_paths,
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        seeds=seeds,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        n_samples=args.n_samples,
        catalog_dir=args.catalog_dir,
        output_dir=args.output_dir,
        score_only_path=args.score_only,
        require_seeds=args.seeds is not None,
        reasoning_parser=args.reasoning_parser,
        extra_body=extra_body,
        min_item_date=args.min_item_date,
    )
    overall = summary["aggregated"].get("ALL", {})
    print(
        f"Evaluated {args.model}: "
        f"correct={overall.get('correct')}/{overall.get('total')} "
        f"parse_failures={overall.get('parse_failures')} "
        f"api_errors={overall.get('api_errors')} "
        f"scorer_errors={overall.get('scorer_errors')} "
        f"our_score={overall.get('our_score_mean', 0.0):.4f}"
    )
    if overall.get("api_errors") or overall.get("scorer_errors"):
        # Results are written, but some rows are failures we caused or could not
        # get: fail so sbatch flags it.
        raise SystemExit(3)


if __name__ == "__main__":
    main()
