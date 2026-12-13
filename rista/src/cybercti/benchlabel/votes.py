"""Resumable vote runner: every active voter answers every request of a track.

Input: a JSONL (or a list) of requests ``{item_id, task, messages, prompt_version, ...}``; any
other field (for example ``source_excerpt``) is passed to the track's parser and evidence
checker. The track gives:
- ``parser(content, request) -> (answer, evidence)``: raises ``ValueError`` when the reply does
  not parse; ``evidence`` is a list of ``{"kind": "quote"|"catalog_id", "text": ...}``.
  ``json_parser()`` below is a ready one.
- ``evidence_checker(request, answer, evidence) -> bool``. ``EvidenceChecker`` below checks
  quotes verbatim (whitespace and case folded) against a request field and catalog IDs against
  a set (``attack_ids()`` loads ATT&CK 20.1).

Output, all inside ``<track_dir>/votes/``:
- ``votes.jsonl``: one vote row per (item_id, voter) in the common format;
- ``raw/<voter>/<item>__<n>.json``: every raw response (never overwritten);
- ``call_errors.jsonl``: calls that failed after retries or were refused (no vote row: the pair
  is tried again on the next run);
- ``run_<time>.json``: the summary of each run.

Content refusals: when a provider refuses a prompt on content (HTTP 400 content_policy_violation),
the runner writes a final row for that route (answer null, ``refused: content_policy``) and asks
the substitutes of the slot in order (``substitutes`` in the yaml); a substitute row has its own
model ID and ``substitute_for: <slot>``. Refusals and substitutions are counted apart from API
errors in the run summary.

Resume: a slot with a vote row (not a refusal) is skipped, and so is a slot refused on every
route; a slot refused by some routes goes on with the next. A parse failure is re-asked once; a failure after
the re-ask is a final vote row with ``parse_ok: false``. Only one runner per track folder runs
at a time (``votes/RUNNER.lock``). The runner never writes outside the track folder (the ledger
under ``phase2/ledger`` is written by the client).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from cybercti.benchlabel.client import CallResult, ProviderClient
from cybercti.benchlabel.config import active_voters, load_config, voter_spec
from cybercti.benchlabel.ledger import LedgerRefusal, ProviderStopped, utc_now
from cybercti.benchlabel.locking import shared_lock

PHASE2_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2")
REASK = ("Your reply could not be read as the JSON object the instructions ask for. Reply again with only "
         "that JSON object, with the same fields, and nothing else.")

Parser = Callable[[str, dict], tuple[Any, list[dict]]]
Checker = Callable[[dict, Any, list[dict]], bool]


# ------------------------------------------------------------------ parsing and evidence


def extract_json_object(text: str) -> dict:
    """The JSON object in a reply: the whole text, a fenced block, or the outermost {...}."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL)
    if m:
        t = m.group(1).strip()
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("no JSON object in the reply") from None
        try:
            obj = json.loads(t[i : j + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from None
    if not isinstance(obj, dict):
        raise ValueError("the reply JSON is not an object")
    return obj


def json_parser(required: Iterable[str] = (), evidence_key: str = "evidence") -> Parser:
    """A parser for replies of the form {<answer fields>..., "evidence": [...]}. The answer is
    the object without the evidence key; every ``required`` field must be present."""
    req = tuple(required)

    def parse(content: str, request: dict) -> tuple[Any, list[dict]]:
        obj = extract_json_object(content)
        ev = obj.pop(evidence_key, [])
        missing = [k for k in req if k not in obj]
        if missing:
            raise ValueError(f"missing fields {missing}")
        if not isinstance(ev, list):
            raise ValueError("evidence is not a list")
        evidence = []
        for e in ev:
            if isinstance(e, dict) and e.get("kind") in ("quote", "catalog_id") and isinstance(e.get("text"), str):
                evidence.append({"kind": e["kind"], "text": e["text"]})
            elif isinstance(e, str):
                evidence.append({"kind": "quote", "text": e})
        return obj, evidence

    return parse


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().casefold()


class EvidenceChecker:
    """Evidence is ok when it is not empty and every item checks: a quote found verbatim
    (whitespace, case and curly quotes folded) in ``request[source_field]``, or a catalog ID in
    ``catalog_ids``. ``require_all=False`` accepts when at least one item checks."""

    def __init__(self, source_field: str = "source_excerpt", catalog_ids: set[str] | None = None,
                 require_all: bool = True, min_quote_chars: int = 8) -> None:
        self.source_field = source_field
        self.catalog_ids = {c.upper() for c in (catalog_ids or set())}
        self.require_all = require_all
        self.min_quote_chars = min_quote_chars

    def item_ok(self, request: dict, e: dict) -> bool:
        if e.get("kind") == "quote":
            q = _norm(e.get("text") or "")
            return len(q) >= self.min_quote_chars and q in _norm(str(request.get(self.source_field) or ""))
        if e.get("kind") == "catalog_id":
            return (e.get("text") or "").strip().upper() in self.catalog_ids
        return False

    def __call__(self, request: dict, answer: Any, evidence: list[dict]) -> bool:
        if not evidence:
            return False
        oks = [self.item_ok(request, e) for e in evidence]
        return all(oks) if self.require_all else any(oks)


def attack_ids(path: str | Path = "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs/attack/enterprise-attack.json",
               include_deprecated: bool = False) -> set[str]:
    """Every ATT&CK external ID (techniques, tactics, groups, software, campaigns, mitigations,
    data sources) in the STIX bundle; revoked or deprecated objects only when asked."""
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    out = set()
    for o in bundle.get("objects", []):
        if not include_deprecated and (o.get("revoked") or o.get("x_mitre_deprecated")):
            continue
        for r in o.get("external_references") or []:
            if r.get("source_name") == "mitre-attack" and r.get("external_id"):
                out.add(str(r["external_id"]).upper())
    return out


# ------------------------------------------------------------------ runner


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:150]


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip() and ln.endswith("\n"):
                rows.append(json.loads(ln))
    return rows


class VoteRunner:
    def __init__(self, track_dir: str | Path, track: str, parser: Parser, evidence_checker: Checker, *,
                 cfg: dict | None = None, voters: list[str] | None = None, json_mode: bool = True,
                 phase2_root: str | Path = PHASE2_ROOT, clients: dict[str, ProviderClient] | None = None,
                 threads_per_voter: int | None = None) -> None:
        self.cfg = cfg or load_config()
        self.track = track
        self.track_dir = Path(track_dir)
        root = Path(phase2_root)
        if not _inside(self.track_dir, root) or self.track_dir.resolve() == root.resolve():
            raise ValueError(f"track folder {self.track_dir} is not a folder under {root}")
        self.vdir = self.track_dir / "votes"
        self.parser = parser
        self.checker = evidence_checker
        self.voters = voters or active_voters(self.cfg)
        self.specs = {v: voter_spec(self.cfg, v) for v in self.voters}
        slots = [s["slot"] for s in self.specs.values()]
        if len(slots) != len(set(slots)):
            raise ValueError(f"two voters fill one slot: {dict(zip(self.voters, slots, strict=True))}")
        # Substitutes per slot, asked in order when the slot's voter refuses a prompt on content.
        subs = self.cfg.get("substitutes") or {}
        self.chains: dict[str, list[str]] = {}
        self.all_specs = dict(self.specs)
        for v in self.voters:
            slot = self.specs[v]["slot"]
            chain = [v] + [s for s in subs.get(slot, []) if s != v]
            for s in chain[1:]:
                self.all_specs[s] = voter_spec(self.cfg, s)
                if self.all_specs[s]["slot"] != slot:
                    raise ValueError(f"substitute {s} is not in slot {slot}")
            self.chains[v] = chain
        self.json_mode = json_mode
        self.clients = clients or {}
        self.threads_per_voter = threads_per_voter
        self._wlock = threading.Lock()

    # files ---------------------------------------------------------------

    def _append(self, name: str, row: dict) -> None:
        path = self.vdir / name
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._wlock, shared_lock(self.vdir / f"{name}.lock", self.cfg.get("ledger", {}).get("lock_mode", "fcntl")):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())

    def _save_raw(self, voter: str, item_id: str, res: CallResult, messages: list[dict]) -> str:
        d = self.vdir / "raw" / _safe(voter)
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        while True:
            p = d / f"{_safe(item_id)}__{n}.json"
            try:
                with open(p, "x", encoding="utf-8") as fh:
                    json.dump({"item_id": item_id, "voter": voter, "date_utc": utc_now(), "outcome": res.outcome,
                               "error": res.error, "usage": res.usage, "cost_usd": res.cost_usd,
                               "reasoning": res.reasoning, "content": res.content, "messages_sent": len(messages),
                               "response": res.raw}, fh, ensure_ascii=False)
                return str(p)
            except FileExistsError:
                n += 1

    def slot_state(self) -> dict[tuple[str, str], dict]:
        """Per (item_id, slot): whether a vote that is not a content refusal exists, and which
        routes (voter names) refused the prompt."""
        st: dict[tuple[str, str], dict] = {}
        for r in read_jsonl(self.vdir / "votes.jsonl"):
            s = st.setdefault((r["item_id"], r["voter"]), {"final": False, "refused_routes": set()})
            if r.get("refused"):
                s["refused_routes"].add(r.get("voter_name") or r["voter"])
            else:
                s["final"] = True
        return st

    def is_done(self, st: dict[tuple[str, str], dict], item_id: str, voter: str) -> bool:
        s = st.get((item_id, self.specs[voter]["slot"]))
        if s is None:
            return False
        return s["final"] or all(r in s["refused_routes"] for r in self.chains[voter])

    def done_pairs(self) -> set[tuple[str, str]]:
        st = self.slot_state()
        return {(i, self.specs[v]["slot"]) for (i, _slot) in st for v in self.voters
                if self.specs[v]["slot"] == _slot and self.is_done(st, i, v)}

    def client_for(self, provider: str) -> ProviderClient:
        with self._wlock:
            if provider not in self.clients:
                self.clients[provider] = ProviderClient(self.cfg, provider, self.track)
            return self.clients[provider]

    # one vote ------------------------------------------------------------

    def params_of(self, spec: dict, max_tokens: int) -> dict:
        p = dict(spec.get("params") or {})
        if self.json_mode:
            p["response_format"] = {"type": "json_object"}
        return p

    def vote(self, voter: str, req: dict, substitute_rank: int = 0) -> dict | None:
        """One vote of ``voter`` (a voter or substitute name). Returns the vote row, a refusal
        row (``refused: content_policy``) when the provider refuses the prompt on content, or None
        after an API error (no row: the pair is tried again on the next run)."""
        spec = dict(self.all_specs[voter])
        sub = {"substitute_for": spec["slot"], "substitute_rank": substitute_rank} if substitute_rank else {}
        mt = int(req.get("max_tokens") or spec.get("max_tokens") or 4096)
        spec["params"] = self.params_of(spec, mt)
        client = self.client_for(spec["provider"])
        messages = [{"role": m["role"], "content": m["content"]} for m in req["messages"]]
        usage_sum = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": None, "cached_input_tokens": 0}
        cost, raw_paths, reasked, perr = 0.0, [], False, None
        answer, evidence, parse_ok = None, [], False
        for attempt in range(2):
            res = client.call(spec, messages, max_tokens=mt,
                              meta={"item_id": req["item_id"], "task": req.get("task"), "attempt": attempt})
            raw_paths.append(self._save_raw(voter, req["item_id"], res, messages))
            cost += res.cost_usd
            if not res.ok and res.outcome == "content_refused":
                row = {"item_id": req["item_id"], "task": req.get("task"), "voter": spec["slot"], "voter_name": voter,
                       "provider": spec["provider"], "model_id": spec["model"],
                       "prompt_version": req.get("prompt_version"), "date_utc": utc_now(),
                       "params": {"max_tokens": mt, **spec["params"]}, "answer": None, "evidence": [],
                       "evidence_ok": False, "parse_ok": False, "parse_error": None, "reasked": attempt > 0,
                       "refused": "content_policy", "refusal_error": res.error, **sub,
                       "usage": usage_sum, "cost_usd": round(cost, 8), "raw_path": raw_paths[-1],
                       "raw_paths": raw_paths}
                self._append("votes.jsonl", row)
                return row
            if not res.ok:
                self._append("call_errors.jsonl", {"item_id": req["item_id"], "task": req.get("task"), "voter": voter,
                                                   "model_id": spec["model"], "date_utc": utc_now(),
                                                   "outcome": res.outcome, "error": res.error, "cost_usd": res.cost_usd,
                                                   "attempt": attempt, "raw_path": raw_paths[-1]})
                return None
            u = res.usage or {}
            for k in ("input_tokens", "output_tokens", "cached_input_tokens"):
                usage_sum[k] += int(u.get(k) or 0)
            if u.get("reasoning_tokens") is not None:
                usage_sum["reasoning_tokens"] = (usage_sum["reasoning_tokens"] or 0) + int(u["reasoning_tokens"])
            try:
                answer, evidence = self.parser(res.content or "", req)
                parse_ok, perr = True, None
                break
            except Exception as exc:  # noqa: BLE001 - any parser error is a parse failure
                perr = f"{type(exc).__name__}: {exc}"[:300]
                if attempt == 0:
                    reasked = True
                    messages = [*messages, {"role": "assistant", "content": res.content or ""},
                                {"role": "user", "content": REASK}]
        ev_err = None
        try:
            ev_ok = bool(parse_ok and self.checker(req, answer, evidence))
        except Exception as exc:  # noqa: BLE001 - a checker error counts as unchecked evidence
            ev_ok, ev_err = False, f"{type(exc).__name__}: {exc}"[:300]
        row = {
            "item_id": req["item_id"], "task": req.get("task"), "voter": spec["slot"], "voter_name": voter,
            "provider": spec["provider"],
            "model_id": spec["model"], "prompt_version": req.get("prompt_version"), "date_utc": utc_now(),
            "params": {"max_tokens": mt, "token_param": spec.get("token_param", "max_tokens"), **spec["params"],
                       **({"extra_body": spec["extra_body"]} if spec.get("extra_body") else {})},
            "answer": answer if parse_ok else None, "evidence": evidence if parse_ok else [],
            "evidence_ok": ev_ok, "evidence_error": ev_err, "parse_ok": parse_ok, "parse_error": perr,
            "reasked": reasked, **sub,
            "usage": usage_sum, "cost_usd": round(cost, 8), "raw_path": raw_paths[-1], "raw_paths": raw_paths,
        }
        self._append("votes.jsonl", row)
        return row

    # run -----------------------------------------------------------------

    def run(self, requests: Iterable[dict] | str | Path, limit: int | None = None) -> dict:
        reqs = read_jsonl(Path(requests)) if isinstance(requests, (str, Path)) else list(requests)
        for r in reqs:
            for k in ("item_id", "task", "messages", "prompt_version"):
                if k not in r:
                    raise ValueError(f"request {r.get('item_id')} lacks {k}")
        self.vdir.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(self.vdir / "RUNNER.lock", os.O_RDWR | os.O_CREAT, 0o664)
        try:
            try:
                fcntl.lockf(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError(f"another vote runner holds {self.vdir / 'RUNNER.lock'}") from None
            return self._run(reqs, limit)
        finally:
            with contextlib.suppress(OSError):
                fcntl.lockf(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def _run(self, reqs: list[dict], limit: int | None) -> dict:
        t0 = time.time()
        st = self.slot_state()
        done = {(i, s) for (i, s), x in st.items() if x["final"]}
        todo = {v: [r for r in reqs if not self.is_done(st, r["item_id"], v)] for v in self.voters}
        if limit:
            todo = {v: rs[:limit] for v, rs in todo.items()}
        stats = {v: Counter() for v in self.voters}
        stopped: dict[str, str] = {}
        cost = {v: 0.0 for v in self.voters}

        def work(v: str, r: dict) -> None:
            if v in stopped:
                stats[v]["skipped_after_stop"] += 1
                return
            refused_before = (st.get((r["item_id"], self.specs[v]["slot"])) or {}).get("refused_routes", set())
            for rank, route in enumerate(self.chains[v]):
                if route in refused_before:
                    continue
                if route in stopped:  # a substitute whose provider stopped: try again on a later run
                    stats[v]["substitute_unavailable"] += 1
                    return
                try:
                    row = self.vote(route, r, substitute_rank=rank)
                except LedgerRefusal as exc:
                    stopped.setdefault(route, str(exc))
                    stats[v]["ledger_refused"] += 1
                    self._append("call_errors.jsonl", {"item_id": r["item_id"], "task": r.get("task"),
                                                       "voter": route, "date_utc": utc_now(), "outcome": "refused",
                                                       "error": str(exc), "stopped": isinstance(exc, ProviderStopped)})
                    return
                if row is None:
                    stats[v]["api_error"] += 1
                    return
                cost[v] += row["cost_usd"]
                if row.get("refused"):
                    stats[v]["content_refused"] += 1
                    stats[v][f"content_refused:{row['model_id']}"] += 1
                    continue
                stats[v]["votes"] += 1
                if rank:
                    stats[v]["substituted"] += 1
                    stats[v][f"substituted_by:{row['model_id']}"] += 1
                stats[v]["parse_ok"] += int(row["parse_ok"])
                stats[v]["evidence_ok"] += int(row["evidence_ok"])
                stats[v]["reasked"] += int(row["reasked"])
                return
            stats[v]["refused_on_every_route"] += 1

        pools = []
        for v, rs in todo.items():
            n = self.threads_per_voter or int(self.specs[v]["provider_cfg"].get("max_concurrency") or 4)
            pool = ThreadPoolExecutor(max_workers=max(1, n))
            pools.append((pool, [pool.submit(work, v, r) for r in rs]))
        for pool, futs in pools:
            for f in futs:
                f.result()
            pool.shutdown()
        summary = {"track": self.track, "track_dir": str(self.track_dir), "date_utc": utc_now(),
                   "requests": len(reqs), "already_done": len(done), "voters": {
                       v: {"model_id": self.specs[v]["model"], "todo": len(todo[v]), **stats[v],
                           "cost_usd": round(cost[v], 6), "stopped": stopped.get(v)} for v in self.voters},
                   "seconds": round(time.time() - t0, 1)}
        with open(self.vdir / f"run_{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}_{uuid.uuid4().hex[:6]}.json", "x", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
        return summary


def run_votes(requests: Iterable[dict] | str | Path, track_dir: str | Path, track: str, parser: Parser,
              evidence_checker: Checker, **kw: Any) -> dict:
    limit = kw.pop("limit", None)
    return VoteRunner(track_dir, track, parser, evidence_checker, **kw).run(requests, limit=limit)
