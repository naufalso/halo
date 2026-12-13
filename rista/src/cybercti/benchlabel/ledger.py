"""Append-only spend ledger per provider, shared by every process on every node.

Files under the ledger directory (``phase2/ledger/``):
- ``<provider>.jsonl``: events, one JSON object per line, never rewritten.
  ``reserve`` {rid, track, usd, model, ts, host, pid}; ``settle`` {rid, usd, outcome, ...};
  ``stop`` {reason}.
- ``<provider>.lock``: the lock file (see ``locking``). Every read and write of the provider's
  files happens under it.
- ``<provider>.rate.json``: the next free call start time (shared call spacing, the rate limit).
- ``STOPPED_<provider>``: written once when the provider stops (missing usage, error rate,
  exhausted quota). Every later reservation is refused.

Cap rule: a reservation of ``usd`` is refused when settled spend plus open reservations plus
``usd`` would pass the provider cap, or the same sum for the track would pass its sub-cap.
A reservation that is never settled (a killed process) keeps counting at its reserved amount;
after ``stale_s`` it no longer counts toward the concurrency limit, and the next reserving
process settles it at the reserved amount (outcome ``stale``). A settle that arrives after that
books only the difference.

Content refusals (outcome ``content_refused``) do not count either. ``unstop`` clears a stop
after the orchestrator decides so.

Error stop: when more than ``error_max`` of the last ``error_window`` settled calls ended in an
error after retries (outcome ``error``), the provider stops. Rate-limit failures, stale
reservations and cap refusals do not count.
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import socket
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cybercti.benchlabel.locking import shared_lock

COUNTED_OUTCOMES = ("ok", "error", "no_usage")


class LedgerRefusal(RuntimeError):
    """A reservation was refused (cap, track sub-cap, or provider stopped)."""


class CapRefused(LedgerRefusal):
    pass


class ProviderStopped(LedgerRefusal):
    pass


def utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class LedgerState:
    offset: int = 0
    settled: float = 0.0
    settled_by_track: dict[str, float] = field(default_factory=lambda: collections.defaultdict(float))
    open: dict[str, dict] = field(default_factory=dict)
    closed: dict[str, float] = field(default_factory=dict)
    recent: collections.deque = field(default_factory=lambda: collections.deque(maxlen=50))
    calls: int = 0
    outcomes: collections.Counter = field(default_factory=collections.Counter)
    stopped: str | None = None
    bad_lines: int = 0
    overruns: int = 0


class Ledger:
    def __init__(self, ledger_dir: str | Path, provider: str, cap_usd: float,
                 track_caps: dict[str, float], *, lock_mode: str = "fcntl", stale_s: float = 1800.0,
                 error_window: int = 50, error_max: int = 5, rpm: float | None = None,
                 max_concurrency: int | None = None, live_s: float | None = None) -> None:
        self.dir = Path(ledger_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.cap = float(cap_usd)
        self.track_caps = {k: float(v) for k, v in track_caps.items()}
        self.lock_mode = lock_mode
        self.stale_s = float(stale_s)
        # A reservation older than live_s no longer holds a concurrency place (a killed process
        # frees its places after about one request timeout); it still counts toward the caps
        # until stale_s, when it is booked at the reserved amount.
        self.live_s = float(live_s) if live_s is not None else self.stale_s
        self.error_window = int(error_window)
        self.error_max = int(error_max)
        self.rpm = float(rpm) if rpm else None
        self.max_concurrency = int(max_concurrency) if max_concurrency else None
        self.path = self.dir / f"{provider}.jsonl"
        self.lock_path = self.dir / f"{provider}.lock"
        self.rate_path = self.dir / f"{provider}.rate.json"
        self.stop_path = self.dir / f"STOPPED_{provider}"
        self.state = LedgerState(recent=collections.deque(maxlen=self.error_window))
        self.host = socket.gethostname()

    @classmethod
    def from_config(cls, cfg: dict, provider: str) -> Ledger:
        p = cfg["providers"][provider]
        led = cfg.get("ledger") or {}
        return cls(led.get("dir"), provider, p["cap_usd"], p.get("track_caps") or {},
                   lock_mode=led.get("lock_mode", "fcntl"), stale_s=float(p.get("stale_s", 1800)),
                   error_window=int(led.get("error_window", 50)), error_max=int(led.get("error_max", 5)),
                   rpm=p.get("rpm"), max_concurrency=p.get("max_concurrency"),
                   live_s=float(p.get("live_s") or float(p.get("request_timeout_s", 300)) + 60))

    # ------------------------------------------------------------ internals (lock held)

    def _lock(self):
        return shared_lock(self.lock_path, self.lock_mode)

    def _apply(self, ev: dict) -> None:
        st = self.state
        kind = ev.get("event")
        if kind == "reserve":
            st.open[ev["rid"]] = ev
        elif kind == "settle":
            rid = ev["rid"]
            rec = st.open.pop(rid, None)
            usd = float(ev.get("usd") or 0.0)
            st.settled += usd
            track = ev.get("track") or (rec or {}).get("track") or "?"
            st.settled_by_track[track] += usd
            st.closed[rid] = st.closed.get(rid, 0.0) + usd
            if ev.get("late"):
                return
            outcome = ev.get("outcome", "ok")
            st.outcomes[outcome] += 1
            st.calls += 1
            if outcome in COUNTED_OUTCOMES:
                st.recent.append(outcome)
            if ev.get("overrun"):
                st.overruns += 1
        elif kind == "stop":
            st.stopped = st.stopped or ev.get("reason") or "stopped"
        elif kind == "unstop":
            st.stopped = None
            st.recent.clear()  # the errors that stopped the provider no longer count

    def _sync(self) -> None:
        """Read events appended since the last read (by any process); lock held."""
        if not self.path.exists():
            return
        with open(self.path, "rb") as fh:
            fh.seek(self.state.offset)
            data = fh.read()
        if not data:
            return
        end = data.rfind(b"\n")
        if end < 0:
            return  # only a partial line (a writer died mid-line): wait for the next newline
        for raw in data[: end + 1].split(b"\n"):
            if not raw.strip():
                continue
            try:
                self._apply(json.loads(raw))
            except (json.JSONDecodeError, KeyError, TypeError):
                self.state.bad_lines += 1
        self.state.offset += end + 1

    def _append(self, ev: dict) -> dict:
        ev = {"event": ev.pop("event"), **ev, "ts": utc_now(), "host": self.host, "pid": os.getpid()}
        line = (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
        with open(self.path, "ab") as fh:
            size = fh.seek(0, os.SEEK_END)
            if size > self.state.offset:  # a partial line left by a crash: end it first
                line = b"\n" + line
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self._sync()
        return ev

    def _stop(self, reason: str) -> None:
        if self.state.stopped:
            return
        self._append({"event": "stop", "reason": reason})
        if not self.stop_path.exists():
            with open(self.stop_path, "x", encoding="utf-8") as fh:
                fh.write(json.dumps({"provider": self.provider, "reason": reason, "ts": utc_now()}) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

    def _is_stopped(self) -> str | None:
        if self.state.stopped:
            return self.state.stopped
        if self.stop_path.exists():
            return f"stop file {self.stop_path.name}"
        return None

    def _open_sum(self, track: str | None = None) -> float:
        return sum(float(r["usd"]) for r in self.state.open.values() if track is None or r.get("track") == track)

    def _reap_stale(self, now: float) -> None:
        for rid, rec in list(self.state.open.items()):
            if now - float(rec.get("t", now)) > self.stale_s:
                self._append({"event": "settle", "rid": rid, "track": rec.get("track"), "usd": float(rec["usd"]),
                              "outcome": "stale", "note": "never settled; booked at the reservation"})

    # ------------------------------------------------------------ public API

    def reserve(self, track: str, usd: float, model: str = "", meta: dict | None = None,
                wait: bool = True, poll_s: float = 0.5, max_wait_s: float = 3600.0) -> str:
        """Reserve ``usd`` for one call of ``track``. Waits while the provider's concurrency is
        full; raises CapRefused or ProviderStopped. Returns the reservation id."""
        if track not in self.track_caps:
            raise CapRefused(f"{self.provider}: track {track!r} has no sub-cap in the config")
        t0 = time.time()
        while True:
            with self._lock():
                self._sync()
                now = time.time()
                self._reap_stale(now)
                why = self._is_stopped()
                if why:
                    raise ProviderStopped(f"{self.provider} stopped: {why}")
                total = self.state.settled + self._open_sum() + usd
                if total > self.cap + 1e-9:
                    raise CapRefused(f"{self.provider}: {total:.4f} USD would pass the cap {self.cap:.2f}")
                tcap = self.track_caps[track]
                ttotal = self.state.settled_by_track.get(track, 0.0) + self._open_sum(track) + usd
                if ttotal > tcap + 1e-9:
                    raise CapRefused(f"{self.provider}: track {track} {ttotal:.4f} USD would pass its sub-cap {tcap:.2f}")
                live = sum(1 for r in self.state.open.values() if now - float(r.get("t", now)) <= self.live_s)
                if self.max_concurrency is None or live < self.max_concurrency:
                    rid = uuid.uuid4().hex
                    self._append({"event": "reserve", "rid": rid, "track": track, "usd": round(float(usd), 8),
                                  "model": model, "t": now, **(meta or {})})
                    return rid
            if not wait or time.time() - t0 > max_wait_s:
                raise CapRefused(f"{self.provider}: concurrency full for {time.time() - t0:.0f} s")
            time.sleep(poll_s)

    def settle(self, rid: str, usd: float, outcome: str = "ok", **extra: Any) -> None:
        """Book the real cost of a reserved call. ``outcome``: ok, error, no_usage, rate_limited."""
        with self._lock():
            self._sync()
            rec = self.state.open.get(rid)
            ev: dict[str, Any] = {"event": "settle", "rid": rid, "outcome": outcome, **extra}
            if rec is None:
                already = self.state.closed.get(rid)
                if already is None:
                    raise KeyError(f"unknown reservation {rid}")
                ev.update(usd=round(float(usd) - already, 8), late=True, reported_usd=float(usd))
            else:
                ev.update(usd=round(float(usd), 8), track=rec.get("track"), reserved_usd=float(rec["usd"]))
                if float(usd) > float(rec["usd"]) + 1e-9:
                    ev["overrun"] = True
            self._append(ev)
            if outcome == "no_usage":
                self._stop(extra.get("stop_reason") or "a response came back without a usage field")
            errs = sum(1 for o in self.state.recent if o == "error")
            if errs > self.error_max:
                self._stop(f"{errs} of the last {len(self.state.recent)} calls ended in an error after retries")

    def unstop(self, reason: str) -> str | None:
        """Clear a stop (needs the orchestrator's decision): an ``unstop`` event, the error window
        cleared, and the stop file renamed aside (``STOPPED_<provider>.<time>.cleared``)."""
        with self._lock():
            self._sync()
            moved = None
            if self.stop_path.exists():
                moved = self.stop_path.with_name(f"{self.stop_path.name}.{time.strftime('%Y%m%dT%H%M%S')}.cleared")
                os.rename(self.stop_path, moved)
            self._append({"event": "unstop", "reason": reason, "stop_file_moved_to": str(moved) if moved else None})
            return str(moved) if moved else None

    def stop(self, reason: str) -> None:
        with self._lock():
            self._sync()
            self._stop(reason)

    def rate_slot(self) -> float:
        """Take the next shared call start time (call spacing 60/rpm s over all processes) and
        sleep until it. Returns the start time."""
        if not self.rpm:
            return time.time()
        spacing = 60.0 / self.rpm
        with self._lock():
            now = time.time()
            nxt = 0.0
            if self.rate_path.exists():
                try:
                    nxt = float(json.loads(self.rate_path.read_text(encoding="utf-8"))["next"])
                except (json.JSONDecodeError, KeyError, ValueError, OSError):
                    nxt = now + spacing  # unreadable: be conservative
            start = max(now, nxt)
            tmp = self.rate_path.with_name(f"{self.rate_path.name}.{self.host}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"next": start + spacing, "by": f"{self.host}:{os.getpid()}"}), encoding="utf-8")
            os.replace(tmp, self.rate_path)
        time.sleep(max(0.0, start - time.time()))
        return start

    def status(self) -> dict:
        with self._lock():
            self._sync()
            st = self.state
            now = time.time()
            tracks = {}
            for t, cap in self.track_caps.items():
                s = st.settled_by_track.get(t, 0.0)
                o = self._open_sum(t)
                tracks[t] = {"settled": round(s, 6), "open": round(o, 6), "cap": cap, "headroom": round(cap - s - o, 6)}
            open_total = self._open_sum()
            return {"provider": self.provider, "cap": self.cap, "settled": round(st.settled, 6),
                    "open_reservations": len(st.open), "open_usd": round(open_total, 6),
                    "stale_open": sum(1 for r in st.open.values() if now - float(r.get("t", now)) > self.stale_s),
                    "headroom": round(self.cap - st.settled - open_total, 6), "calls": st.calls,
                    "outcomes": dict(st.outcomes), "errors_in_window": sum(1 for o in st.recent if o == "error"),
                    "window": len(st.recent), "overruns": st.overruns, "bad_lines": st.bad_lines,
                    "stopped": self._is_stopped(), "tracks": tracks}
