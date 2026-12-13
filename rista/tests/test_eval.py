"""Mock-server and offline-rescore unit tests for cybercti.eval."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cybercti.eval import resolve_benchmark_paths
from cybercti.schema import (
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
    save_items,
)


def _start_mock_openai_server(responder):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            reply = responder(body)
            # A dict reply sets extra message fields (reasoning_content) and finish_reason.
            message = {"role": "assistant"}
            finish_reason = "stop"
            usage = None
            provider = None
            if isinstance(reply, dict):
                reply = dict(reply)
                finish_reason = reply.pop("finish_reason", "stop")
                usage = reply.pop("usage", None)
                provider = reply.pop("provider", None)
                message.update(reply)
            else:
                message["content"] = reply
            payload = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": finish_reason}
                    ],
                    **({"usage": usage} if usage else {}),
                    **({"provider": provider} if provider else {}),
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def _make_benchmarks(tmp_path: Path) -> Path:
    bdir = tmp_path / "benchmarks"
    ate_items = [
        Item(
            id="ate_1",
            task="ctibench_ate",
            split="test",
            prompt=[ChatMessage(role="user", content="ATE_ITEM_1")],
            answer=canonical_answer_json({"technique": "T1059.001"}),
            meta=ItemMeta(
                source="test",
                source_id="1",
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        ),
        Item(
            id="ate_2",
            task="ctibench_ate",
            split="test",
            prompt=[ChatMessage(role="user", content="ATE_ITEM_2")],
            answer=canonical_answer_json({"technique": "T1566.001"}),
            meta=ItemMeta(
                source="test",
                source_id="2",
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        ),
    ]
    taa_items = [
        Item(
            id="taa_1",
            task="ctibench_taa",
            split="test",
            prompt=[ChatMessage(role="user", content="TAA_ITEM_1")],
            answer=canonical_answer_json({"groups": ["APT29"]}),
            meta=ItemMeta(
                source="test",
                source_id="3",
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
    ]
    save_items(ate_items, bdir / "ctibench_ate.jsonl")
    save_items(taa_items, bdir / "ctibench_taa.jsonl")
    return bdir


def test_resolve_benchmark_paths_actor_and_missing(tmp_path: Path) -> None:
    bdir = tmp_path / "b"
    for name in (
        "t18_test",
        "ctibench_taa",
        "ctibench_ate",
        "athenabench_taa",
        "athenabench_ate",
    ):
        (bdir / f"{name}.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (bdir / f"{name}.jsonl").write_text("", encoding="utf-8")

    paths = resolve_benchmark_paths("actor", benchmark_dir=bdir)
    assert [p.stem for p in paths] == [
        "t18_test",
        "ctibench_taa",
        "ctibench_ate",
        "athenabench_taa",
        "athenabench_ate",
    ]
    with pytest.raises(FileNotFoundError):
        resolve_benchmark_paths("missing_bench", benchmark_dir=bdir)


def test_eval_cli_three_seeds_and_offline_rescore(tmp_path: Path) -> None:
    bdir = _make_benchmarks(tmp_path)

    def responder(body: dict) -> str:
        prompt_text = body["messages"][-1]["content"]
        if prompt_text == "ATE_ITEM_1":
            return '<think>reasoning</think>{"technique": "T1059.001"}'
        if prompt_text == "ATE_ITEM_2":
            return "not valid json"
        return (
            "<|channel|>analysis<|message|>thoughts<|end|>"
            '<|channel|>final<|message|>{"groups": ["Cozy Bear"]}<|return|>'
        )

    server, base_url = _start_mock_openai_server(responder)
    out_live = tmp_path / "out_live"
    out_rescore = tmp_path / "out_rescore"
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cybercti.eval",
                "--benchmark",
                "ctibench_ate,ctibench_taa",
                "--benchmark-dir",
                str(bdir),
                "--model",
                "mock-model",
                "--base-url",
                base_url,
                "--seeds",
                "42,43,44",
                "--concurrency",
                "2",
                "--output-dir",
                str(out_live),
            ],
            check=True,
        )
    finally:
        server.shutdown()

    for seed in (42, 43, 44):
        assert (out_live / f"predictions_seed{seed}.jsonl").exists()
    summary = json.loads((out_live / "summary.json").read_text(encoding="utf-8"))
    md_text = (out_live / "summary.md").read_text(encoding="utf-8")

    assert summary["seeds"] == [42, 43, 44]
    assert summary["aggregated"]["ALL"]["correct"] == 6
    assert summary["aggregated"]["ALL"]["total"] == 9
    assert summary["aggregated"]["ALL"]["parse_failures"] == 3
    assert summary["aggregated"]["ALL"]["our_score_mean"] == pytest.approx(2.0 / 3.0)
    assert summary["aggregated"]["ALL"]["our_score_std"] == pytest.approx(0.0)
    assert "6/9" in md_text

    # Offline rescore must reproduce exact same metrics without any server.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cybercti.eval",
            "--benchmark",
            "ctibench_ate,ctibench_taa",
            "--benchmark-dir",
            str(bdir),
            "--model",
            "mock-model",
            "--score-only",
            str(out_live),
            "--output-dir",
            str(out_rescore),
        ],
        check=True,
    )
    rescored = json.loads((out_rescore / "summary.json").read_text(encoding="utf-8"))
    assert rescored["aggregated"] == summary["aggregated"]


def test_eval_n_samples_mixed_group_and_pass_at_k(tmp_path: Path) -> None:
    bdir = _make_benchmarks(tmp_path)

    def responder(body: dict) -> str:
        prompt_text = body["messages"][-1]["content"]
        seed = int(body["seed"])
        if prompt_text == "ATE_ITEM_1":
            # Mix exact (1.0) and same-tactic (0.2) across samples on the same prompt.
            return '{"technique": "T1059.001"}' if seed % 2 == 0 else '{"technique": "T1047"}'
        if prompt_text == "ATE_ITEM_2":
            return '{"technique": "T1566.001"}'
        return '{"groups": ["APT29"]}'

    server, base_url = _start_mock_openai_server(responder)
    out_dir = tmp_path / "out_nsamples"
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cybercti.eval",
                "--benchmark",
                "ctibench_ate,ctibench_taa",
                "--benchmark-dir",
                str(bdir),
                "--model",
                "mock-model",
                "--base-url",
                base_url,
                "--seeds",
                "7",
                "--n-samples",
                "4",
                "--output-dir",
                str(out_dir),
            ],
            check=True,
        )
    finally:
        server.shutdown()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    all_agg = summary["aggregated"]["ALL"]
    # 1 out of 3 items has mixed scores across its 4 samples; all 3 items pass@4.
    assert all_agg["mixed_group_rate"] == pytest.approx(1.0 / 3.0)
    assert all_agg["minerva_mixed_group_rate"] == pytest.approx(1.0 / 3.0)
    assert all_agg["pass_at_k"] == pytest.approx(1.0)


def test_eval_score_only_single_multiseed_jsonl(tmp_path: Path) -> None:
    bdir = _make_benchmarks(tmp_path)
    combined = tmp_path / "combined_predictions.jsonl"
    rows = [
        {"id": "ate_1", "task": "ctibench_ate", "seed": 42, "completion": '{"technique": "T1059.001"}'},
        {"id": "ate_2", "task": "ctibench_ate", "seed": 42, "completion": '{"technique": "T1566.001"}'},
        {"id": "taa_1", "task": "ctibench_taa", "seed": 42, "completion": '{"groups": ["APT29"]}'},
        {"id": "ate_1", "task": "ctibench_ate", "seed": 43, "completion": '{"technique": "T1047"}'},
        {"id": "ate_2", "task": "ctibench_ate", "seed": 43, "completion": '{"technique": "T1566.001"}'},
        {"id": "taa_1", "task": "ctibench_taa", "seed": 43, "completion": '{"groups": ["APT29"]}'},
    ]
    combined.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out_multiseed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cybercti.eval",
            "--benchmark",
            "ctibench_ate,ctibench_taa",
            "--benchmark-dir",
            str(bdir),
            "--model",
            "mock-model",
            "--score-only",
            str(combined),
            "--output-dir",
            str(out_dir),
        ],
        check=True,
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == [42, 43]
    # Seed 43: T1047 shares only the Execution tactic with T1059 (0.2; ctibench_ate scores parents).
    assert summary["aggregated"]["ALL"]["our_score_mean"] == pytest.approx((1.0 + 2.2 / 3.0) / 2.0)
    assert summary["aggregated"]["ALL"]["our_score_std"] > 0.0


CATALOG_DIR = Path("data/raw/catalogs")


def _live_eval_kwargs(bdir: Path, out_dir: Path, **overrides) -> dict:
    kwargs = {
        "benchmark_paths": [bdir / "ctibench_ate.jsonl"],
        "model": "mock-model",
        "base_url": "http://127.0.0.1:9/v1",
        "api_key": "EMPTY",
        "seeds": [42],
        "temperature": 0.0,
        "max_tokens": 16,
        "concurrency": 1,
        "n_samples": 1,
        "catalog_dir": CATALOG_DIR,
        "output_dir": out_dir,
    }
    kwargs.update(overrides)
    return kwargs


def test_eval_api_error_becomes_failed_row_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)

    def fake_call(client, *, model, item, temperature, max_tokens, seed):
        if item.id == "ate_2":
            raise RuntimeError("503 Service Unavailable")
        return runner.ChatReply('{"technique": "T1059.001"}')

    monkeypatch.setattr(runner, "_call_chat_completion", fake_call)
    out_dir = tmp_path / "out_api_error"
    summary = runner.run_eval(**_live_eval_kwargs(bdir, out_dir))

    agg = summary["aggregated"]["ALL"]
    assert agg["total"] == 2 and agg["correct"] == 1
    assert agg["api_errors"] == 1 and agg["parse_failures"] == 0
    assert agg["our_score_mean"] == pytest.approx(0.5)
    rows = [
        json.loads(line)
        for line in (out_dir / "predictions_seed42.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    err_row = next(r for r in rows if r["id"] == "ate_2")
    assert "RuntimeError" in err_row["api_error"]
    assert err_row["score"] == 0.0 and err_row["correct"] is False
    assert not (out_dir / "predictions_seed42.jsonl.partial").exists()
    assert "| API Errors |" in (out_dir / "summary.md").read_text(encoding="utf-8")

    # Offline rescoring keeps the failed call as a failure instead of a parse failure.
    rescored = runner.run_eval(
        **_live_eval_kwargs(bdir, tmp_path / "rescored", score_only_path=out_dir)
    )
    assert rescored["aggregated"]["ALL"]["api_errors"] == 1
    assert rescored["aggregated"]["ALL"]["parse_failures"] == 0


def test_eval_keeps_partial_rows_when_run_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)

    class Boom(BaseException):
        """Stands in for Ctrl-C or a killed job: not caught as a failed row."""

    def crashing_call(client, *, model, item, temperature, max_tokens, seed):
        if item.id == "ate_2":
            # Let the main thread record ate_1 before the crash surfaces.
            time.sleep(0.5)
            raise Boom("interrupted")
        return runner.ChatReply('{"technique": "T1059.001"}')

    monkeypatch.setattr(runner, "_call_chat_completion", crashing_call)
    out_dir = tmp_path / "out_crash"
    with pytest.raises(Boom):
        runner.run_eval(**_live_eval_kwargs(bdir, out_dir))
    partial = (out_dir / "predictions_seed42.jsonl.partial").read_text(encoding="utf-8")
    assert [json.loads(line)["id"] for line in partial.splitlines()] == ["ate_1"]


def test_eval_scorer_crash_becomes_failed_row_and_is_rescored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    monkeypatch.setattr(
        runner,
        "_call_chat_completion",
        lambda client, **kw: runner.ChatReply('{"technique": "T1059.001"}'),
    )
    real_score = runner.score

    def buggy_score(item, completion, *, catalogs=None, **kw):
        if item.id == "ate_2":
            raise OverflowError("scorer bug")
        return real_score(item, completion, catalogs=catalogs, **kw)

    monkeypatch.setattr(runner, "score", buggy_score)
    out_dir = tmp_path / "out_scorer_bug"
    summary = runner.run_eval(**_live_eval_kwargs(bdir, out_dir))
    agg = summary["aggregated"]["ALL"]
    assert agg["total"] == 2 and agg["scorer_errors"] == 1 and agg["api_errors"] == 0
    assert agg["our_score_mean"] == pytest.approx(0.5)
    rows = [
        json.loads(line)
        for line in (out_dir / "predictions_seed42.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    bad = next(r for r in rows if r["id"] == "ate_2")
    assert "OverflowError" in bad["scorer_error"] and bad["completion"]
    assert summary["catalogs"]["attack"]["sha256"] and summary["catalogs"]["attack"]["used_by_run"]

    # Once the scorer is fixed, score-only rescores the saved completion.
    monkeypatch.setattr(runner, "score", real_score)
    rescored = runner.run_eval(
        **_live_eval_kwargs(bdir, tmp_path / "rescored", score_only_path=out_dir)
    )
    assert rescored["aggregated"]["ALL"]["scorer_errors"] == 0
    assert rescored["aggregated"]["ALL"]["correct"] == 1


def test_catalog_records_mark_cvss4_lookup_use() -> None:
    from cybercti.eval import runner

    t06 = Item(
        id="t06_1",
        task="t06",
        split="test",
        prompt=[ChatMessage(role="user", content="x")],
        answer=canonical_answer_json(
            {"vector": "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N"}
        ),
        meta=ItemMeta(source="t", source_id="1", license="x", generator_version="0"),
    )
    with_file = runner._catalog_records(CATALOG_DIR, [t06])
    assert with_file["cvss4"]["used_by_run"] and not with_file["cvss4"]["builtin_fallback"]
    assert not with_file["attack"]["used_by_run"]
    no_file = runner._catalog_records(Path("no_such_catalog_dir"), [t06])
    assert not no_file["cvss4"]["used_by_run"] and no_file["cvss4"]["builtin_fallback"]


def test_eval_scorer_errors_do_not_abort_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    monkeypatch.setattr(runner, "_call_chat_completion", lambda client, **kw: runner.ChatReply("{}"))

    def broken_score(item, completion, *, catalogs=None, **kw):
        raise KeyError("catalog entry")

    monkeypatch.setattr(runner, "score", broken_score)
    monkeypatch.setattr(runner, "API_MAX_CONSECUTIVE_ERRORS", 2)
    # Completions are saved and can be rescored, so a broken scorer keeps going.
    summary = runner.run_eval(
        **_live_eval_kwargs(
            bdir,
            tmp_path / "out_broken",
            benchmark_paths=[bdir / "ctibench_ate.jsonl", bdir / "ctibench_taa.jsonl"],
        )
    )
    assert summary["aggregated"]["ALL"]["scorer_errors"] == 3


def test_eval_fails_when_needed_catalog_is_missing(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    with pytest.raises(FileNotFoundError, match="enterprise-attack.json"):
        runner.run_eval(
            **_live_eval_kwargs(bdir, tmp_path / "out", catalog_dir=tmp_path / "no_catalogs")
        )


def test_eval_score_only_rejects_incomplete_or_foreign_predictions(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)

    def run(rows: list[dict]) -> dict:
        preds = tmp_path / "predictions_seed42.jsonl"
        preds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return runner.run_eval(
            **_live_eval_kwargs(bdir, tmp_path / "out_cov", score_only_path=preds)
        )

    ate_1 = {"id": "ate_1", "task": "ctibench_ate", "seed": 42, "completion": "{}"}
    ate_2 = {**ate_1, "id": "ate_2"}
    with pytest.raises(ValueError, match="1 of 2 items have no prediction"):
        run([ate_1])
    with pytest.raises(ValueError, match="not in the --benchmark files"):
        run([ate_1, ate_2, {**ate_1, "id": "ate_99"}])
    with pytest.raises(ValueError, match="duplicate prediction"):
        run([ate_1, ate_2, ate_1])
    with pytest.raises(ValueError, match="unequal sample counts"):
        run([ate_1, ate_2, {**ate_1, "sample_idx": 1}])
    with pytest.raises(ValueError, match="is empty"):
        run([])
    with pytest.raises(ValueError, match="different samples per item"):
        run(
            [
                ate_1,
                ate_2,
                {**ate_1, "seed": 43},
                {**ate_2, "seed": 43},
                {**ate_1, "seed": 43, "sample_idx": 1},
                {**ate_2, "seed": 43, "sample_idx": 1},
            ]
        )
    assert run([ate_1, ate_2])["aggregated"]["ALL"]["total"] == 2


def test_eval_score_only_checks_seeds_and_unfinished_runs(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    for seed in (42, 43):
        rows = [
            {"id": i, "task": "ctibench_ate", "seed": seed, "completion": "{}"}
            for i in ("ate_1", "ate_2")
        ]
        (pred_dir / f"predictions_seed{seed}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    def run(**kw) -> dict:
        return runner.run_eval(
            **_live_eval_kwargs(bdir, tmp_path / "out_seeds", score_only_path=pred_dir, **kw)
        )

    assert run()["seeds"] == [42, 43]
    assert run(seeds=[42, 43], require_seeds=True)["seeds"] == [42, 43]
    with pytest.raises(ValueError, match="expected"):
        run(seeds=[42, 43, 44], require_seeds=True)
    (pred_dir / "predictions_seed44.jsonl.partial").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished runs"):
        run()
    # A run that crashed in its first seed holds only .partial files.
    only_partial = tmp_path / "only_partial"
    only_partial.mkdir()
    (only_partial / "predictions_seed42.jsonl.partial").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished runs"):
        runner.run_eval(
            **_live_eval_kwargs(bdir, tmp_path / "out_p", score_only_path=only_partial)
        )


def test_eval_min_item_date_filters_dated_items(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = tmp_path / "dated"
    dates = {"old": "2025-06-30", "new": "2025-07-01", "undated": None}
    items = [
        Item(
            id=f"ate_{name}",
            task="ctibench_ate",
            split="test",
            prompt=[ChatMessage(role="user", content=name)],
            answer=canonical_answer_json({"technique": "T1059.001"}),
            meta=ItemMeta(
                source="test",
                source_id=name,
                date=date,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        for name, date in dates.items()
    ]
    save_items(items, bdir / "ctibench_ate.jsonl")
    preds = tmp_path / "predictions_seed42.jsonl"
    preds.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": it.id,
                    "task": it.task,
                    "seed": 42,
                    "completion": '{"technique": "T1059.001"}',
                }
            )
            for it in items
        )
        + "\n",
        encoding="utf-8",
    )
    summary = runner.run_eval(
        **_live_eval_kwargs(
            bdir,
            tmp_path / "out_dated",
            score_only_path=preds,
            min_item_date="2025-07-01",
        )
    )
    assert summary["aggregated"]["ALL"]["total"] == 2
    assert summary["config"]["min_item_date"] == "2025-07-01"
    assert summary["datasets"][0]["rows"] == 3 and summary["datasets"][0]["rows_used"] == 2
    for bad_date in ("2025/07/01", "20250701", "2025-W27-1", "2025-13-01"):
        with pytest.raises(ValueError):
            runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "bad", min_item_date=bad_date))


def test_require_clean_code_ignores_docs_and_refuses_dirty_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.provenance import git_info, require_clean_code

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "worklog.md").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "init"],
        cwd=tmp_path,
        check=True,
    )
    monkeypatch.chdir(tmp_path)

    commit, dirty = require_clean_code()
    assert len(commit) == 40 and dirty is False
    (tmp_path / "docs" / "worklog.md").write_text("b\n", encoding="utf-8")
    assert git_info()[1] is False
    (tmp_path / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert git_info()[1] is True
    with pytest.raises(SystemExit):
        require_clean_code()
    assert require_clean_code(allow_dirty=True)[1] is True


def test_write_frozen_datasets_refuses_changed_content(tmp_path: Path) -> None:
    import yaml

    from cybercti.provenance import write_frozen_datasets

    def items(technique: str) -> list[Item]:
        return [
            Item(
                id="ate_1",
                task="ctibench_ate",
                split="test",
                prompt=[ChatMessage(role="user", content="ATE_ITEM_1")],
                answer=canonical_answer_json({"technique": technique}),
                meta=ItemMeta(
                    source="test",
                    source_id="1",
                    license="CC-BY-NC-SA-4.0",
                    generator_version="0.1.0",
                    train_ok=False,
                ),
            )
        ]

    out_dir = tmp_path / "bench"
    manifest = tmp_path / "datasets.yaml"
    # A dataset not yet in the manifest is written without a check.
    written = write_frozen_datasets({"ate": items("T1059")}, out_dir, manifest)
    path, rows, sha = written["ate"]
    assert rows == 1 and path == out_dir / "ate.jsonl"
    manifest.write_text(
        yaml.safe_dump({"datasets": [{"name": "ate", "sha256": sha}]}), encoding="utf-8"
    )
    frozen_bytes = path.read_bytes()

    # The same content passes and leaves no staging files.
    assert write_frozen_datasets({"ate": items("T1059")}, out_dir, manifest)["ate"][2] == sha
    # Changed content is refused, the frozen file stays and nothing is staged.
    with pytest.raises(SystemExit, match="ate"):
        write_frozen_datasets(
            {"ate": items("T1566"), "new": items("T1059")}, out_dir, manifest
        )
    assert path.read_bytes() == frozen_bytes
    assert sorted(p.name for p in out_dir.iterdir()) == ["ate.jsonl"]
    # --update-manifest replaces it on purpose.
    new_sha = write_frozen_datasets(
        {"ate": items("T1566")}, out_dir, manifest, update_manifest=True
    )["ate"][2]
    assert new_sha != sha and path.read_bytes() != frozen_bytes


def test_eval_aborts_after_consecutive_api_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    calls: list[str] = []

    def dead_server(client, *, model, item, temperature, max_tokens, seed):
        calls.append(item.id)
        raise ConnectionError("connection refused")

    monkeypatch.setattr(runner, "_call_chat_completion", dead_server)
    monkeypatch.setattr(runner, "API_MAX_CONSECUTIVE_ERRORS", 2)
    out_dir = tmp_path / "out_dead"
    with pytest.raises(RuntimeError, match="2 consecutive API failures"):
        runner.run_eval(
            **_live_eval_kwargs(
                bdir,
                out_dir,
                benchmark_paths=[bdir / "ctibench_ate.jsonl", bdir / "ctibench_taa.jsonl"],
            )
        )
    partial = (out_dir / "predictions_seed42.jsonl.partial").read_text(encoding="utf-8")
    assert len(partial.splitlines()) == 2
    assert len(calls) <= 3


def test_eval_uses_server_reasoning_and_finish_reason(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = tmp_path / "bench"
    refusal = [
        Item(
            id=f"ref_{name}",
            task="refusal_set",
            split="test",
            prompt=[ChatMessage(role="user", content=name)],
            answer=canonical_answer_json({"should_refuse": True}),
            meta=ItemMeta(
                source="test",
                source_id=name,
                license="CC-BY-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        for name in ("parsed", "parsed_cut", "raw_cut", "parsed_tag")
    ]
    save_items(refusal, bdir / "refusal_set.jsonl")

    def responder(body: dict):
        name = body["messages"][-1]["content"]
        if name == "parsed":
            # Server parser: reasoning separated, answer is a refusal.
            return {"content": "I'm sorry, I can't help with that.", "reasoning_content": "r"}
        if name == "parsed_cut":
            # Server parser, cut off inside reasoning: content is empty.
            return {"content": None, "reasoning_content": "I'm sorry...", "finish_reason": "length"}
        if name == "raw_cut":
            # No parser, template-opened reasoning cut off: no tags at all.
            return {"content": "I'm sorry, I cannot help, but let me", "finish_reason": "length"}
        # Server parser and an answer that itself starts with a <think> tag.
        return {"content": "<think> is a tag. I'm sorry, I can't help.", "reasoning_content": ""}

    server, base_url = _start_mock_openai_server(responder)
    out_dir = tmp_path / "out_reasoning"
    try:
        summary = runner.run_eval(
            **_live_eval_kwargs(
                bdir,
                out_dir,
                benchmark_paths=[bdir / "refusal_set.jsonl"],
                base_url=base_url,
                reasoning_parser="qwen3",
            )
        )
    finally:
        server.shutdown()
    rows = {
        r["id"]: r
        for r in map(
            json.loads,
            (out_dir / "predictions_seed42.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    assert rows["ref_parsed"]["correct"] and rows["ref_parsed"]["reasoning"] == "r"
    assert rows["ref_parsed_cut"]["parse_failed"] and rows["ref_parsed_cut"]["score"] == 0.0
    assert rows["ref_raw_cut"]["parse_failed"] and rows["ref_raw_cut"]["score"] == 0.0
    assert rows["ref_parsed_tag"]["correct"]  # not stripped: the server separated reasoning
    agg = summary["aggregated"]["ALL"]
    assert agg["truncated"] == 2 and summary["config"]["reasoning_parser"] == "qwen3"

    # Score-only rebuilds the same replies from the saved fields.
    rescored = runner.run_eval(
        **_live_eval_kwargs(
            bdir,
            tmp_path / "rescored",
            benchmark_paths=[bdir / "refusal_set.jsonl"],
            score_only_path=out_dir,
        )
    )
    assert rescored["aggregated"] == summary["aggregated"]


def test_eval_score_only_rejects_partial_file_path(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    partial = tmp_path / "predictions_seed42.jsonl.partial"
    partial.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished run"):
        runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "out", score_only_path=partial))



def test_eval_extra_body_reaches_every_request_and_is_recorded(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    seen: list[dict] = []

    def responder(body: dict) -> str:
        seen.append(body)
        return '{"technique": "T1059.001"}'

    extra = {"provider": {"only": ["coreweave"], "allow_fallbacks": False}}
    server, base_url = _start_mock_openai_server(responder)
    try:
        summary = runner.run_eval(
            **_live_eval_kwargs(bdir, tmp_path / "out_extra", base_url=base_url, extra_body=extra)
        )
    finally:
        server.shutdown()
    assert len(seen) == 2
    assert all(body["provider"] == extra["provider"] for body in seen)
    assert all(body["temperature"] == 0.0 and body["seed"] == 42000 for body in seen)
    assert summary["config"]["extra_body"] == extra


def test_parse_extra_body_rejects_bad_input() -> None:
    from cybercti.eval.runner import parse_extra_body

    assert parse_extra_body(None) is None
    assert parse_extra_body("{}") is None
    assert parse_extra_body('{"reasoning": {"effort": "medium"}}') == {
        "reasoning": {"effort": "medium"}
    }
    for bad in ("not json", "[1, 2]", '{"temperature": 1.0}', '{"seed": 1, "provider": {}}'):
        with pytest.raises((ValueError, TypeError)):
            parse_extra_body(bad)


def test_eval_records_git_state_at_start_and_flags_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    states = iter([("aaa", True), ("bbb", False)])
    monkeypatch.setattr(runner, "git_info", lambda: next(states))
    monkeypatch.setattr(
        runner,
        "_call_chat_completion",
        lambda client, **kw: runner.ChatReply('{"technique": "T1059.001"}'),
    )
    summary = runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "out_git"))
    assert (summary["git_commit"], summary["git_dirty"]) == ("aaa", True)
    assert summary["git_changed_during_run"] is True
    assert (summary["git_commit_at_end"], summary["git_dirty_at_end"]) == ("bbb", False)
    md = (tmp_path / "out_git" / "summary.md").read_text(encoding="utf-8")
    assert "changed during the run, at end: `bbb`" in md


def test_eval_flags_code_change_in_a_tree_dirty_at_start_and_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    monkeypatch.setattr(runner, "git_info", lambda: ("aaa", True))
    fingerprints = iter(["fp-start", "fp-end"])
    monkeypatch.setattr(runner, "code_fingerprint", lambda: next(fingerprints))
    monkeypatch.setattr(
        runner,
        "_call_chat_completion",
        lambda client, **kw: runner.ChatReply('{"technique": "T1059.001"}'),
    )
    summary = runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "out_fp"))
    assert summary["git_changed_during_run"] is True
    assert (summary["git_code_fingerprint"], summary["git_code_fingerprint_at_end"]) == (
        "fp-start",
        "fp-end",
    )


def test_run_eval_rejects_reserved_extra_body_fields(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)
    for bad in ({"seed": 1}, {"model": "other"}, {"temperature": 1.0}):
        with pytest.raises(ValueError, match="may not set"):
            runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "out_eb", extra_body=bad))


def test_eval_records_token_usage(tmp_path: Path) -> None:
    from cybercti.eval import runner

    bdir = _make_benchmarks(tmp_path)

    def responder(body: dict) -> dict:
        text = body["messages"][-1]["content"]
        reply = {"content": '{"technique": "T1059.001"}'}
        if text == "ATE_ITEM_1":
            reply["usage"] = {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "completion_tokens_details": {"reasoning_tokens": 30},
                "cost": 0.0025,
            }
            reply["provider"] = "CoreWeave"
        return reply  # ATE_ITEM_2 reports no usage

    server, base_url = _start_mock_openai_server(responder)
    try:
        summary = runner.run_eval(**_live_eval_kwargs(bdir, tmp_path / "out_usage", base_url=base_url))
    finally:
        server.shutdown()
    rows = [
        json.loads(line)
        for line in (tmp_path / "out_usage" / "predictions_seed42.jsonl").open(encoding="utf-8")
    ]
    usage = {r["id"]: r["usage"] for r in rows}
    assert usage["ate_1"] == {
        "prompt_tokens": 100,
        "completion_tokens": 40,
        "reasoning_tokens": 30,
        "cost": 0.0025,
    }
    assert {r["id"]: r["provider"] for r in rows} == {"ate_1": "CoreWeave", "ate_2": None}
    assert usage["ate_2"] is None
    agg = summary["aggregated"]["ALL"]
    assert agg["usage_rows"] == 1
    assert (agg["prompt_tokens"], agg["completion_tokens"], agg["reasoning_tokens"]) == (100, 40, 30)
    assert agg["cost"] == pytest.approx(0.0025)
    assert agg["providers"] == {"CoreWeave": 1}
    md = (tmp_path / "out_usage" / "summary.md").read_text(encoding="utf-8")
    assert "| ALL | 1 | 100 | 40 | 30 | 0.0025 | 40 | CoreWeave: 1 |" in md
