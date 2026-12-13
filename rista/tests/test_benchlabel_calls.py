"""Tests for the labelling kit, step 1: ledger, lock, client, vote runner, prices. No paid calls."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
from pathlib import Path

import pytest

from cybercti.benchlabel import client as client_mod
from cybercti.benchlabel.client import (
    ProviderClient,
    parse_usage,
    price_usage,
    worst_case_usd,
)
from cybercti.benchlabel.config import BannedModel, check_model_allowed, voter_spec
from cybercti.benchlabel.keys import read_key, redact
from cybercti.benchlabel.ledger import CapRefused, Ledger, ProviderStopped
from cybercti.benchlabel.prices import (
    html_lines,
    parse_baseten,
    parse_meta,
    parse_openai,
    parse_openai_model_page,
    parse_openrouter,
)
from cybercti.benchlabel.votes import (
    EvidenceChecker,
    VoteRunner,
    extract_json_object,
    json_parser,
)

PRICE = {"provider": "fake", "input": 1.0, "cached_input": 0.1, "output": 2.0, "reasoning_in_completion": True}


def make_cfg(tmp: Path, cap: float = 1.0, track_caps: dict | None = None) -> dict:
    return {
        "ledger": {"dir": str(tmp / "ledger"), "lock_mode": "fcntl", "error_window": 50, "error_max": 5},
        "providers": {"fake": {"base_url": "https://api.fake.test/v1", "key_env": "FAKE_KEY", "cap_usd": cap,
                               "track_caps": track_caps or {"A": cap, "reserve": 0.1}, "max_concurrency": 16,
                               "max_retries": 2, "max_rate_limit_retries": 3}},
        "models": {"m1": PRICE, "m2": PRICE},
        "voters": {"V1": {"provider": "fake", "model": "m1", "max_tokens": 100},
                   "V2": {"provider": "fake", "model": "m2", "max_tokens": 100}},
        "active_voters": ["V1", "V2"],
    }


# ------------------------------------------------------------------ fake OpenAI client


class _Resp:
    def __init__(self, body: dict) -> None:
        self.text = json.dumps(body)
        self.headers = {"x-ratelimit-limit-requests": "10"}
        self.status_code = 200


class _Raw:
    def __init__(self, body: dict) -> None:
        self.http_response = _Resp(body)


class FakeStatusError(Exception):
    def __init__(self, status: int, code: str = "") -> None:
        super().__init__(f"status {status}")
        self.status_code = status
        self.body = {"error": {"code": code}} if code else None


class FakeHTTP:
    """Stands in for openai.OpenAI: ``script`` maps a call number to a reply or an exception;
    ``default`` makes the reply from the request."""

    def __init__(self, default=None, script: dict | None = None) -> None:
        self.calls = 0
        self.lock = threading.Lock()
        self.script = script or {}
        self.default = default or (lambda kw: body('{"label": "x", "evidence": []}'))
        self.chat = self
        self.completions = self
        self.with_raw_response = self
        self.requests: list[dict] = []

    def create(self, **kw):
        with self.lock:
            n = self.calls
            self.calls += 1
            self.requests.append(kw)
        out = self.script.get(n)
        if out is None:
            out = self.default(kw)
        if isinstance(out, Exception):
            raise out
        return _Raw(out)


def body(content: str, usage: dict | None = None, with_usage: bool = True) -> dict:
    b = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}
    if with_usage:
        b["usage"] = usage or {"prompt_tokens": 100, "completion_tokens": 50,
                               "completion_tokens_details": {"reasoning_tokens": 20}}
    return b


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)


# ------------------------------------------------------------------ ledger arithmetic


def test_ledger_reserve_settle_and_caps(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 0.6, "B": 0.0, "reserve": 0.4})
    r1 = led.reserve("A", 0.3)
    r2 = led.reserve("A", 0.3)
    with pytest.raises(CapRefused):  # track A: 0.6 open + 0.01 > 0.6
        led.reserve("A", 0.01)
    with pytest.raises(CapRefused):  # B has a zero sub-cap
        led.reserve("B", 0.001)
    with pytest.raises(CapRefused):  # unknown track
        led.reserve("Z", 0.001)
    led.settle(r1, 0.05)
    r3 = led.reserve("A", 0.25)  # 0.05 settled + 0.3 open + 0.25 = 0.6
    st = led.status()
    assert st["settled"] == pytest.approx(0.05)
    assert st["open_reservations"] == 2
    assert st["tracks"]["A"]["headroom"] == pytest.approx(0.0)
    r4 = led.reserve("reserve", 0.35)
    with pytest.raises(CapRefused):  # provider cap: 0.05 + 0.3 + 0.25 + 0.35 + 0.06 > 1.0
        led.reserve("reserve", 0.06)
    for r in (r2, r3, r4):
        led.settle(r, 0.0)
    assert led.status()["headroom"] == pytest.approx(0.95)


def test_ledger_state_shared_between_instances(tmp_path):
    a = Ledger(tmp_path, "p", 1.0, {"A": 1.0})
    b = Ledger(tmp_path, "p", 1.0, {"A": 1.0})
    rid = a.reserve("A", 0.7)
    with pytest.raises(CapRefused):
        b.reserve("A", 0.4)
    b.settle(rid, 0.1)  # a reservation from another process can be settled
    assert a.status()["settled"] == pytest.approx(0.1)
    assert b.reserve("A", 0.8)


def test_settle_above_reservation_is_booked_as_overrun(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0})
    rid = led.reserve("A", 0.1)
    led.settle(rid, 0.15)
    st = led.status()
    assert st["settled"] == pytest.approx(0.15) and st["overruns"] == 1


def test_stale_reservation_booked_at_reservation_then_late_settle(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, stale_s=0.0)
    rid = led.reserve("A", 0.2)
    led2 = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, stale_s=0.0)
    led2.reserve("A", 0.1)  # reaps the first one at its reserved amount
    assert led2.status()["outcomes"].get("stale") >= 1
    led.settle(rid, 0.05)  # the late real cost books only the difference
    led3 = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, stale_s=1e9)
    st = led3.status()
    assert st["settled"] == pytest.approx(0.05) and st["open_usd"] == pytest.approx(0.1)


def test_concurrency_limit_waits_or_refuses(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, max_concurrency=1)
    r = led.reserve("A", 0.1)
    with pytest.raises(CapRefused, match="concurrency"):
        led.reserve("A", 0.1, wait=False)
    led.settle(r, 0.1)
    led.reserve("A", 0.1, wait=False)


def test_error_stop_after_more_than_five_errors_in_fifty(tmp_path):
    led = Ledger(tmp_path, "p", 10.0, {"A": 10.0})
    for _ in range(20):
        led.settle(led.reserve("A", 0.01), 0.01, outcome="rate_limited")  # never counted
    for _ in range(5):
        led.settle(led.reserve("A", 0.01), 0.01, outcome="error")
    assert led.status()["stopped"] is None
    led.settle(led.reserve("A", 0.01), 0.01, outcome="error")
    assert led.status()["stopped"]
    assert (tmp_path / "STOPPED_p").exists()
    with pytest.raises(ProviderStopped):
        led.reserve("A", 0.01)


def test_error_window_slides(tmp_path):
    led = Ledger(tmp_path, "p", 10.0, {"A": 10.0})
    for _ in range(5):
        led.settle(led.reserve("A", 0.01), 0.01, outcome="error")
    for _ in range(50):
        led.settle(led.reserve("A", 0.001), 0.001, outcome="ok")
    for _ in range(5):
        led.settle(led.reserve("A", 0.01), 0.01, outcome="error")
    assert led.status()["stopped"] is None


def test_partial_line_from_a_crash_is_skipped(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0})
    led.settle(led.reserve("A", 0.1), 0.1)
    with open(tmp_path / "p.jsonl", "ab") as fh:
        fh.write(b'{"event": "reserve", "rid": "half')
    led2 = Ledger(tmp_path, "p", 1.0, {"A": 1.0})
    led2.settle(led2.reserve("A", 0.1), 0.1)
    st = Ledger(tmp_path, "p", 1.0, {"A": 1.0}).status()
    assert st["settled"] == pytest.approx(0.2) and st["bad_lines"] == 1


# ------------------------------------------------------------------ lock under parallel writers


def _writer(d: str, n_threads: int, out: str) -> None:
    led = Ledger(d, "lk", 2.0, {"T": 2.0})
    got = []

    def loop():
        k = 0
        while True:
            try:
                rid = led.reserve("T", 0.01, wait=False)
            except CapRefused:
                break
            led.settle(rid, 0.01)
            k += 1
        got.append(k)

    ts = [threading.Thread(target=loop) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    Path(out).write_text(str(sum(got)))


def test_lock_parallel_processes_and_threads(tmp_path):
    ctx = mp.get_context("fork")
    ps = [ctx.Process(target=_writer, args=(str(tmp_path), 3, str(tmp_path / f"n{i}"))) for i in range(4)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert sum(int((tmp_path / f"n{i}").read_text()) for i in range(4)) == 200
    lines = (tmp_path / "lk.jsonl").read_text().splitlines()
    ev = [json.loads(x) for x in lines]
    rids = [e["rid"] for e in ev if e["event"] == "reserve"]
    assert len(rids) == len(set(rids)) == 200
    assert sum(1 for e in ev if e["event"] == "settle") == 200
    assert Ledger(tmp_path, "lk", 2.0, {"T": 2.0}).status()["settled"] == pytest.approx(2.0)


def test_mkdir_lock_mode(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, lock_mode="mkdir")
    led.settle(led.reserve("A", 0.5), 0.5)
    assert led.status()["settled"] == pytest.approx(0.5)


# ------------------------------------------------------------------ client


def test_client_prices_reported_tokens_and_settles(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP()
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    res = pc.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert res.ok and res.usage["reasoning_tokens"] == 20
    assert res.cost_usd == pytest.approx((100 * 1.0 + 50 * 2.0) / 1e6)
    st = pc.ledger.status()
    assert st["settled"] == pytest.approx(res.cost_usd) and st["open_reservations"] == 0
    assert http.requests[0]["max_tokens"] == 100


def test_client_missing_usage_stops_provider(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP(default=lambda kw: body("{}", with_usage=False))
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    spec = voter_spec(cfg, "V1")
    with pytest.raises(ProviderStopped):
        pc.call(spec, [{"role": "user", "content": "hi"}])
    assert (tmp_path / "ledger" / "STOPPED_fake").exists()
    st = pc.ledger.status()
    assert st["settled"] == pytest.approx(worst_case_usd(PRICE, client_mod.estimate_input_tokens(
        [{"role": "user", "content": "hi"}]), 100))
    with pytest.raises(ProviderStopped):
        pc.call(spec, [{"role": "user", "content": "hi"}])
    assert http.calls == 1


def test_client_retries_rate_limit_without_counting_error(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP(script={0: FakeStatusError(429), 1: FakeStatusError(503)})
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    res = pc.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert res.ok and res.attempts == 3 and res.rate_limited_retries == 1


def test_client_books_a_timed_out_attempt_and_never_resends_a_bad_body(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP(script={0: TimeoutError("read timed out")})
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    res = pc.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert res.ok and res.attempts == 2 and res.meta["possibly_billed_retries"] == 1
    assert pc.ledger.status()["settled"] == pytest.approx(res.cost_usd + res.reserved_usd)

    class NotJSON(FakeHTTP):
        def create(self, **kw):
            raw = super().create(**kw)
            raw.http_response.text = "<html>gateway</html>"
            return raw

    http2 = NotJSON()
    pc2 = ProviderClient(make_cfg(tmp_path / "b"), "fake", "A", http_client=http2)
    res2 = pc2.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert not res2.ok and res2.outcome == "error" and http2.calls == 1
    assert pc2.ledger.status()["settled"] == pytest.approx(res2.reserved_usd)


def test_client_error_settles_at_reservation_and_quota_stops(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP(default=lambda kw: FakeStatusError(400))
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    res = pc.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert not res.ok and res.outcome == "error" and http.calls == 1
    assert pc.ledger.status()["settled"] == pytest.approx(res.reserved_usd)
    http2 = FakeHTTP(default=lambda kw: FakeStatusError(429, "insufficient_quota"))
    pc2 = ProviderClient(make_cfg(tmp_path / "q"), "fake", "A", http_client=http2)
    res2 = pc2.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
    assert res2.outcome == "quota" and pc2.ledger.status()["stopped"]


def test_banned_models_refused_before_any_call(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP()
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    for bad in ("muse-spark-1.3-contributor", "google/gemma-4-26B", "RISys-Lab/CyberCTI-SFT", "gpt-6.2-sol"):
        spec = dict(voter_spec(cfg, "V1"), model=bad)
        with pytest.raises(BannedModel):
            pc.call(spec, [{"role": "user", "content": "hi"}])
    assert http.calls == 0
    with pytest.raises(BannedModel):
        check_model_allowed("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1")
    check_model_allowed("gpt-6.2-sol", "https://api.openai.com/v1")
    check_model_allowed("deepseek-ai/DeepSeek-V4-Pro-0813", "https://inference.baseten.co/v1")


def test_usage_and_price_parsing():
    u = parse_usage({"prompt_tokens": 1000, "completion_tokens": 500,
                     "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100},
                     "completion_tokens_details": {"reasoning_tokens": 300}})
    price = {"input": 2.0, "cached_input": 0.1, "cache_write_input": 2.5, "output": 10.0}
    usd, src = price_usage(u, dict(price, reasoning_in_completion=True))
    assert src == "price_table"
    assert usd == pytest.approx((500 * 2.0 + 400 * 0.1 + 100 * 2.5 + 500 * 10.0) / 1e6)
    usd2, _ = price_usage(u, dict(price, reasoning_in_completion=False))
    assert usd2 == pytest.approx(usd + 300 * 10.0 / 1e6)
    u3 = parse_usage({"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0123})
    assert price_usage(u3, price) == (0.0123, "provider")
    assert parse_usage(None) is None and parse_usage({}) is None


def test_keys_read_one_variable_and_redact(tmp_path):
    env = tmp_path / ".env"
    env.write_text("module purge\nexport FAKE_KEY='test-key-abcdefghijklmnop1234'\nOTHER=1\n")
    v = read_key("FAKE_KEY", env)
    assert v == "test-key-abcdefghijklmnop1234"
    assert "abcdefghijklmnop" not in redact(f"error with key {v} in it")
    env.write_text("FAKE_KEY=first-value-0001\nFAKE_KEY=second-value-0002\n")
    assert read_key("FAKE_KEY", env) == "first-value-0001"


# ------------------------------------------------------------------ prices


def test_price_parsers():
    oa = html_lines("<div>Standard</div><div>Model</div><div>Input</div><div>Output</div><div>Cached input</div>"
                    "<div>30m write</div><div>12h write</div><div>gpt-6.2-sol</div><div>$2.00</div><div>$10.00</div>"
                    "<div>$0.10</div><div>$2.50</div><div>$5.00</div><div>Batch</div><div>Model</div><div>Input</div>"
                    "<div>Output</div><div>Cached input</div><div>gpt-6.2-sol</div><div>$1.00</div><div>$5.00</div>"
                    "<div>$0.05</div>")
    assert parse_openai(oa)["gpt-6.2-sol"] == {"input": 2.0, "output": 10.0, "cached_input": 0.1, "table": "Standard"}
    meta = html_lines("<h2>Muse Spark</h2><p>Models: <code>muse-spark-1.3</code>, <code>muse-spark-1.2</code> "
                      "<code>muse-spark-1.3-contributor</code></p><th>Usage</th><th>Contributor mode (per 1M tokens)</th>"
                      "<th>Standard mode (per 1M tokens)</th><td>Cached input</td><td>$0.002</td><td>$0.15</td>"
                      "<td>Input</td><td>$0.10</td><td>$1.25</td><td>Output</td><td>$0.20</td><td>$4.25</td>")
    m = parse_meta(meta)
    assert m["muse-spark-1.3"]["output"] == 4.25 and m["muse-spark-1.3"]["input"] == 1.25
    assert "muse-spark-1.3-contributor" not in m
    bt = parse_baseten(html_lines("<p>Model</p><p>DeepSeek V4 Pro 0813</p><p>Input</p><p>$1.32</p><p>Cache input</p>"
                                  "<p>$0.132</p><p>Output</p><p>$3.96</p>"))
    assert bt["deepseek-v4-pro-0813"]["output"] == 3.96
    orr = parse_openrouter({"data": [{"id": "openai/gpt-6.2-sol", "pricing": {"prompt": "0.000002",
                                                                              "completion": "0.00001",
                                                                              "input_cache_read": "0.0000001"}}]})
    assert orr["openai/gpt-6.2-sol"] == {"input": 2.0, "output": 10.0, "cached_input": 0.1}


# ------------------------------------------------------------------ vote runner


def _reqs(n: int) -> list[dict]:
    return [{"item_id": f"i{k}", "task": "t01", "prompt_version": "p1", "source_excerpt": "The actor used phishing mail.",
             "messages": [{"role": "user", "content": f"item {k} JSON"}]} for k in range(n)]


def test_vote_runner_resume_reask_and_errors(tmp_path):
    cfg = make_cfg(tmp_path, cap=5.0, track_caps={"A": 5.0})
    good = '{"label": "T1566", "evidence": [{"kind": "quote", "text": "used phishing mail"}]}'

    def reply(kw):
        first, n = kw["messages"][0]["content"], len(kw["messages"])
        if "item 1 " in first:  # never parses, also not after the re-ask
            return body("not json")
        if "item 3 " in first and n == 1:  # the first ask does not parse; the re-ask does
            return body("Sure! The label is T1566.")
        if "item 2 " in first:
            return FakeStatusError(400)
        return body(good)

    http = FakeHTTP(default=reply)
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    track = tmp_path / "trackA"
    parser = json_parser(required=["label"])
    checker = EvidenceChecker(catalog_ids={"T1566"})
    r1 = VoteRunner(track, "A", parser, checker, cfg=cfg, phase2_root=tmp_path, clients={"fake": pc}).run(
        _reqs(4), limit=2)
    assert r1["voters"]["V1"]["todo"] == 2
    s = VoteRunner(track, "A", parser, checker, cfg=cfg, phase2_root=tmp_path, clients={"fake": pc}).run(_reqs(4))
    votes = [json.loads(x) for x in (track / "votes" / "votes.jsonl").read_text().splitlines()]
    pairs = [(v["item_id"], v["voter"]) for v in votes]
    assert len(pairs) == len(set(pairs)) == 6  # items 0, 1, 3 for two voters; item 2 failed
    assert s["voters"]["V1"]["api_error"] == 1
    v1 = {v["item_id"]: v for v in votes if v["voter"] == "V1"}
    assert v1["i1"]["parse_ok"] is False and v1["i1"]["reasked"] is True and len(v1["i1"]["raw_paths"]) == 2
    assert v1["i3"]["parse_ok"] is True and v1["i3"]["reasked"] is True
    assert v1["i3"]["usage"]["input_tokens"] == 200  # both calls are counted
    assert v1["i0"]["parse_ok"] and v1["i0"]["evidence_ok"] and v1["i0"]["answer"] == {"label": "T1566"}
    for k in ("item_id", "task", "voter", "provider", "model_id", "prompt_version", "date_utc", "params", "answer",
              "evidence", "evidence_ok", "parse_ok", "usage", "cost_usd", "raw_path"):
        assert k in v1["i0"]
    assert Path(v1["i0"]["raw_path"]).is_file()
    errors = (track / "votes" / "call_errors.jsonl").read_text().splitlines()
    assert len(errors) == 2
    # a third run only retries the failed pairs
    s3 = VoteRunner(track, "A", parser, checker, cfg=cfg, phase2_root=tmp_path, clients={"fake": pc}).run(_reqs(4))
    assert s3["voters"]["V1"]["todo"] == 1 and s3["voters"]["V2"]["todo"] == 1


def test_vote_runner_refuses_folder_outside_root(tmp_path):
    cfg = make_cfg(tmp_path)
    with pytest.raises(ValueError):
        VoteRunner(tmp_path / ".." / "elsewhere", "A", json_parser(), EvidenceChecker(), cfg=cfg,
                   phase2_root=tmp_path, clients={"fake": object()})


def test_vote_runner_stops_voter_at_cap(tmp_path):
    cfg = make_cfg(tmp_path, cap=0.0001, track_caps={"A": 0.0001})
    http = FakeHTTP()
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    s = VoteRunner(tmp_path / "t", "A", json_parser(), EvidenceChecker(), cfg=cfg, phase2_root=tmp_path,
                   clients={"fake": pc}).run(_reqs(3))
    assert http.calls == 0 and s["voters"]["V1"]["stopped"]


def test_extract_json_and_evidence_checker():
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('Answer: {"a": {"b": 2}} done') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json_object("no json")
    ch = EvidenceChecker(catalog_ids={"T1059"})
    req = {"source_excerpt": "The   loader ran PowerShell\ncommands."}
    assert ch(req, None, [{"kind": "quote", "text": "ran powershell commands"}])
    assert ch(req, None, [{"kind": "catalog_id", "text": "t1059"}])
    assert not ch(req, None, [{"kind": "quote", "text": "ran bash commands"}])
    assert not ch(req, None, [])


def test_dead_reservations_free_concurrency_after_live_window(tmp_path):
    led = Ledger(tmp_path, "p", 1.0, {"A": 1.0}, max_concurrency=1, live_s=0.0, stale_s=1e9)
    led.reserve("A", 0.1)  # a process that died without settling
    led.reserve("A", 0.1, wait=False)  # the place is free again ...
    assert led.status()["open_usd"] == pytest.approx(0.2)  # ... but the money still counts


def test_alternate_voter_fills_its_slot_and_errors_in_track_code(tmp_path):
    cfg = make_cfg(tmp_path, cap=5.0, track_caps={"A": 5.0})
    cfg["alternates"] = {"V1_alt": {"provider": "fake", "model": "m2", "max_tokens": 100, "slot": "V1"}}
    good = '{"label": "T1566", "evidence": [{"kind": "quote", "text": "used phishing mail"}]}'
    pc = ProviderClient(cfg, "fake", "A", http_client=FakeHTTP(default=lambda kw: body(good)))

    def parser(content, req):
        if req["item_id"] == "i1":
            raise AttributeError("track parser bug")
        return json_parser()(content, req)

    def checker(req, answer, evidence):
        if req["item_id"] == "i2":
            raise IndexError("track checker bug")
        return True

    with pytest.raises(ValueError, match="slot"):
        VoteRunner(tmp_path / "t", "A", parser, checker, cfg=cfg, phase2_root=tmp_path, voters=["V1", "V1_alt"],
                   clients={"fake": pc})
    VoteRunner(tmp_path / "t", "A", parser, checker, cfg=cfg, phase2_root=tmp_path, voters=["V1_alt", "V2"],
               clients={"fake": pc}).run(_reqs(3))
    votes = [json.loads(x) for x in (tmp_path / "t" / "votes" / "votes.jsonl").read_text().splitlines()]
    assert len(votes) == 6 and {v["voter"] for v in votes} == {"V1", "V2"}
    alt = {v["item_id"]: v for v in votes if v["voter_name"] == "V1_alt"}
    assert alt["i0"]["voter"] == "V1" and alt["i0"]["model_id"] == "m2"
    assert alt["i1"]["parse_ok"] is False and "AttributeError" in alt["i1"]["parse_error"]
    assert alt["i2"]["evidence_ok"] is False and "IndexError" in alt["i2"]["evidence_error"]
    # V1 itself then counts that slot as done
    s = VoteRunner(tmp_path / "t", "A", parser, checker, cfg=cfg, phase2_root=tmp_path, voters=["V1", "V2"],
                   clients={"fake": pc}).run(_reqs(3))
    assert s["voters"]["V1"]["todo"] == 0


def test_content_refusal_not_counted_and_unstop(tmp_path):
    cfg = make_cfg(tmp_path)
    http = FakeHTTP(default=lambda kw: FakeStatusError(400, "content_policy_violation"))
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    for _ in range(8):
        res = pc.call(voter_spec(cfg, "V1"), [{"role": "user", "content": "hi"}])
        assert res.outcome == "content_refused" and not res.ok
    st = pc.ledger.status()
    assert st["stopped"] is None and st["outcomes"]["content_refused"] == 8
    assert st["settled"] == pytest.approx(8 * res.reserved_usd)  # booked at the reservation
    led = pc.ledger
    for _ in range(6):
        led.settle(led.reserve("A", 0.001), 0.001, outcome="error")
    assert led.status()["stopped"]
    moved = led.unstop("orchestrator decision")
    assert moved and Path(moved).exists() and not (tmp_path / "ledger" / "STOPPED_fake").exists()
    assert Ledger.from_config(cfg, "fake").status()["stopped"] is None
    led.settle(led.reserve("A", 0.001), 0.001, outcome="error")  # the old errors no longer count
    assert led.status()["stopped"] is None


def test_runner_substitutes_after_content_refusal(tmp_path):
    cfg = make_cfg(tmp_path, cap=5.0, track_caps={"A": 5.0})
    cfg["models"]["sub1"] = PRICE
    cfg["models"]["sub2"] = PRICE
    cfg["alternates"] = {"S1": {"provider": "fake", "model": "sub1", "max_tokens": 100, "slot": "V2"},
                         "S2": {"provider": "fake", "model": "sub2", "max_tokens": 100, "slot": "V2"}}
    cfg["substitutes"] = {"V2": ["S1", "S2"]}
    cfg["models"]["m3"] = PRICE
    cfg["voters"]["V3"] = {"provider": "fake", "model": "m3", "max_tokens": 100}
    cfg["active_voters"] = ["V1", "V2", "V3"]
    good = '{"label": "T1566", "evidence": [{"kind": "quote", "text": "used phishing mail"}]}'
    refuse_all = {"m2", "sub1"}  # item i1: every V2 route refuses

    def reply(kw):
        item1 = "item 1 " in kw["messages"][0]["content"]
        if kw["model"] in refuse_all and (item1 or kw["model"] == "m2"):
            return FakeStatusError(400, "content_policy_violation")
        if kw["model"] == "sub2" and item1:
            return FakeStatusError(400, "content_policy_violation")
        return body(good)

    http = FakeHTTP(default=reply)
    pc = ProviderClient(cfg, "fake", "A", http_client=http)
    track = tmp_path / "t"
    s = VoteRunner(track, "A", json_parser(), EvidenceChecker(), cfg=cfg, phase2_root=tmp_path,
                   clients={"fake": pc}).run(_reqs(2))
    v2 = s["voters"]["V2"]
    assert v2["content_refused"] == 4 and v2["substituted"] == 1 and v2["refused_on_every_route"] == 1
    assert v2.get("api_error", 0) == 0
    votes = [json.loads(x) for x in (track / "votes" / "votes.jsonl").read_text().splitlines()]
    i0 = [v for v in votes if v["item_id"] == "i0" and v["voter"] == "V2"]
    assert [v["model_id"] for v in i0] == ["m2", "sub1"]
    assert i0[0]["refused"] == "content_policy" and i0[0]["answer"] is None
    assert i0[1]["substitute_for"] == "V2" and i0[1]["parse_ok"] and not i0[1].get("refused")
    calls = http.calls
    s2 = VoteRunner(track, "A", json_parser(), EvidenceChecker(), cfg=cfg, phase2_root=tmp_path,
                    clients={"fake": pc}).run(_reqs(2))
    assert http.calls == calls and s2["voters"]["V2"]["todo"] == 0  # nothing is asked again

    from cybercti.benchlabel.majority import majorities, refusal_counts, review_rows

    maj = {m["item_id"]: m for m in majorities(votes, lambda a: a["label"])}
    assert maj["i0"]["agreement"] == "unanimous" and maj["i0"]["substitutes"] == {"V2": "sub1"}
    assert maj["i1"]["agreement"] == "two_votes_only" and maj["i1"]["majority_label"] == "T1566"
    assert maj["i1"]["refused_slots"] == ["V2"]
    rc = refusal_counts(votes)["t01"]
    assert rc["content_refused"] == {"m2": 2, "sub1": 1, "sub2": 1} and rc["substitute_votes"] == {"sub1": 1}
    assert rc["slots_refused_on_every_route"] == 1
    rows = {r["item_id"]: r for r in review_rows(_reqs(2), votes, list(maj.values()))}
    v2row = next(v for v in rows["i1"]["votes"] if v["voter"] == "V2")
    assert v2row["answer"].startswith("refused") and rows["i0"]["votes"][1]["model_id"] == "sub1"


def test_openai_model_page_parser():
    lines = html_lines("<p>Text tokens</p><p>Per 1M tokens</p><p>Input</p><p>$1.00</p><p>Cached input</p><p>$0.05</p>"
                       "<p>Cache writes</p><p>$1.25</p><p>Output</p><p>$5.00</p><p>Cached input tokens are</p>")
    assert parse_openai_model_page(lines) == {"input": 1.0, "cached_input": 0.05, "cache_write_input": 1.25,
                                              "output": 5.0}
