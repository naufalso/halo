"""OpenAI-compatible chat completions through the ledger.

One ``call`` = reserve the worst case in the provider's ledger, then up to ``max_retries``
attempts (each attempt first takes a shared rate slot), then settle:
- rate-limit 429: backoff (Retry-After when given), does not count as an error; an
  ``insufficient_quota`` 429 stops the provider;
- 5xx, timeouts and connection errors: backoff and retry;
- other 4xx: no retry; a 400 ``content_policy_violation`` is the outcome ``content_refused``
  (a refusal of this prompt; it does not count toward the error stop).
Settle at the real cost when usage came back, else at the reservation. A successful response
without a usage field settles at the reservation and stops the provider. The SDK's own retries
are off (``max_retries=0``) so that every attempt passes the shared rate limit.

Cost: the provider's own cost field when the response has one, else the price table:
(input - cached) x input + cached x cached_input + output x output, per million tokens, where
output is completion_tokens plus reasoning_tokens only when the model's
``reasoning_in_completion`` is false (when it is true the reasoning is already inside
completion_tokens).
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from cybercti.benchlabel.config import check_model_allowed
from cybercti.benchlabel.keys import read_key, redact
from cybercti.benchlabel.ledger import Ledger, ProviderStopped, utc_now

CHARS_PER_TOKEN_EST = 3.0  # conservative: real CTI text runs near 4 characters per token
MSG_OVERHEAD_TOKENS = 8


@dataclass
class CallResult:
    ok: bool
    content: str | None = None
    reasoning: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    cost_usd: float = 0.0
    cost_source: str = "none"
    reserved_usd: float = 0.0
    raw: dict | None = None
    error: str | None = None
    outcome: str = "ok"
    attempts: int = 0
    seconds: float = 0.0
    rid: str | None = None
    rate_limited_retries: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def estimate_input_tokens(messages: list[dict]) -> int:
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    return math.ceil(chars / CHARS_PER_TOKEN_EST) + MSG_OVERHEAD_TOKENS * len(messages) + 16


def worst_case_usd(price: dict, est_in: int, max_tokens: int) -> float:
    p_in = max(float(price["input"]), float(price.get("cache_write_input") or 0.0))
    return (est_in * p_in + max_tokens * float(price["output"])) / 1e6


def parse_usage(u: dict | None) -> dict[str, Any] | None:
    """Usage in the common format: input_tokens, cached_input_tokens, output_tokens,
    reasoning_tokens (None when not reported), and the provider's cost when given."""
    if not isinstance(u, dict):
        return None
    pin = u.get("prompt_tokens", u.get("input_tokens"))
    pout = u.get("completion_tokens", u.get("output_tokens"))
    if pin is None and pout is None:
        return None
    pd = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cd = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    out = {
        "input_tokens": int(pin or 0),
        "cached_input_tokens": int((pd or {}).get("cached_tokens") or 0),
        "cache_write_tokens": int((pd or {}).get("cache_write_tokens") or 0),
        "output_tokens": int(pout or 0),
        "reasoning_tokens": (cd or {}).get("reasoning_tokens", u.get("reasoning_tokens")),
    }
    if out["reasoning_tokens"] is not None:
        out["reasoning_tokens"] = int(out["reasoning_tokens"])
    cost = u.get("cost")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        out["provider_cost_usd"] = float(cost)
    return out


def price_usage(usage: dict, price: dict) -> tuple[float, str]:
    if "provider_cost_usd" in usage:
        return float(usage["provider_cost_usd"]), "provider"
    cached = min(usage.get("cached_input_tokens") or 0, usage["input_tokens"])
    out_tokens = usage["output_tokens"]
    if not price.get("reasoning_in_completion", True):
        out_tokens += usage.get("reasoning_tokens") or 0
    p_cached = float(price.get("cached_input", price["input"]))
    # Cache writes are part of the prompt tokens; they are billed at the write rate when the
    # model has one.
    written = min(usage.get("cache_write_tokens") or 0, usage["input_tokens"] - cached)
    p_write = float(price.get("cache_write_input") or price["input"])
    usd = ((usage["input_tokens"] - cached - written) * float(price["input"]) + cached * p_cached
           + written * p_write + out_tokens * float(price["output"])) / 1e6
    return usd, "price_table"


def split_message(msg: dict) -> tuple[str, str | None]:
    """Answer text and reasoning text of a chat message (string or list content)."""
    content = msg.get("content")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if isinstance(reasoning, dict):
        reasoning = json.dumps(reasoning)
    if isinstance(content, list):
        texts, thinks = [], []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") in ("text", "output_text"):
                texts.append(part.get("text") or "")
            elif part.get("type") in ("thinking", "reasoning"):
                th = part.get("thinking") or part.get("text") or ""
                thinks.append(th if isinstance(th, str) else json.dumps(th))
        content = "".join(texts)
        reasoning = reasoning or ("".join(thinks) or None)
    return content or "", reasoning


def _status_of(exc: Exception) -> int | None:
    s = getattr(exc, "status_code", None)
    if s is None:
        resp = getattr(exc, "response", None)
        s = getattr(resp, "status_code", None)
    return int(s) if s is not None else None


def _error_code(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error") if isinstance(body.get("error"), dict) else body
        return str(err.get("code") or err.get("type") or "")
    return ""


def _retry_after(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    h = getattr(resp, "headers", None)
    if h is None:
        return None
    for k in ("retry-after", "Retry-After"):
        v = h.get(k)
        if v:
            try:
                return float(v)
            except ValueError:
                return None
    return None


def error_text(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    tail = f" body={json.dumps(body)[:400]}" if body else ""
    return redact(f"{type(exc).__name__}: {exc}{tail}")[:700]


class ProviderClient:
    """Calls to one provider for one track. Thread safe; share one per process and provider."""

    def __init__(self, cfg: dict, provider: str, track: str, *, ledger: Ledger | None = None,
                 http_client: Any = None) -> None:
        self.cfg = cfg
        self.provider = provider
        self.pcfg = cfg["providers"][provider]
        self.track = track
        self.ledger = ledger or Ledger.from_config(cfg, provider)
        self.extra_banned = tuple(cfg.get("banned_model_substrings") or ())
        if http_client is not None:
            self.client = http_client
        else:
            from openai import OpenAI

            self.client = OpenAI(base_url=self.pcfg["base_url"],
                                 api_key=read_key(self.pcfg["key_env"], cfg.get("env_file")),
                                 max_retries=0, timeout=float(self.pcfg.get("request_timeout_s", 300)))

    def _backoff(self, attempt: int, base: float, cap: float = 90.0) -> float:
        return min(cap, base * (2 ** attempt)) * (0.75 + 0.5 * random.random())

    def call(self, spec: dict, messages: list[dict], *, max_tokens: int | None = None,
             meta: dict | None = None) -> CallResult:
        """One chat completion for a voter spec (see config.voter_spec)."""
        model = spec["model"]
        check_model_allowed(model, self.pcfg["base_url"], self.extra_banned)
        price = spec["price"]
        mt = int(max_tokens or spec.get("max_tokens") or 4096)
        est_in = estimate_input_tokens(messages)
        worst = worst_case_usd(price, est_in, int(spec.get("reserve_output_tokens") or mt))
        rid = self.ledger.reserve(self.track, worst, model=model,
                                  meta={"voter": spec.get("name"), "est_input_tokens": est_in, "max_tokens": mt,
                                        **(meta or {})})
        res = CallResult(ok=False, reserved_usd=worst, rid=rid)
        kwargs: dict[str, Any] = {"model": model, "messages": messages,
                                  spec.get("token_param", "max_tokens"): mt}
        for k, v in (spec.get("params") or {}).items():
            if v is not None:
                kwargs[k] = v
        if spec.get("extra_body"):
            kwargs["extra_body"] = spec["extra_body"]
        max_retries = int(self.pcfg.get("max_retries", 4))
        max_rl = int(self.pcfg.get("max_rate_limit_retries", 8))
        t0 = time.time()
        attempt = rl = 0
        # Retries after a failure with no status (timeout, dropped connection) or 408: the provider
        # may have run and billed that attempt, so each is booked at the reservation.
        maybe_billed = 0
        outcome, err, data, text = "error", None, None, None
        while True:
            self.ledger.rate_slot()
            res.attempts += 1
            try:
                raw = self.client.chat.completions.with_raw_response.create(**kwargs)
                text = raw.http_response.text
                hdrs = getattr(raw.http_response, "headers", None) or {}
                res.meta["ratelimit_headers"] = {k: v for k, v in dict(hdrs).items() if "ratelimit" in k.lower()}
                outcome = "ok"
                break
            except Exception as exc:  # noqa: BLE001
                status = _status_of(exc)
                code = _error_code(exc)
                err = error_text(exc)
                if status == 400 and ("content_policy" in code or "content_policy_violation" in err):
                    outcome = "content_refused"  # the provider refuses this prompt; not an outage
                    break
                if status == 429 and ("insufficient_quota" in code or "insufficient_quota" in err):
                    outcome = "quota"
                    break
                if status == 429:
                    if rl >= max_rl:
                        outcome = "rate_limited"
                        break
                    rl += 1
                    time.sleep(_retry_after(exc) or self._backoff(rl, 5.0))
                    continue
                retryable = status is None or status >= 500 or status in (408, 409)
                if not retryable or attempt >= max_retries:
                    outcome = "error"
                    break
                if status is None or status == 408:
                    maybe_billed += 1
                attempt += 1
                time.sleep(self._backoff(attempt, 2.0))
        res.seconds = round(time.time() - t0, 2)
        res.rate_limited_retries = rl
        if outcome == "ok":
            # Parsed outside the retry loop: a billed reply whose body is not JSON is not sent again.
            try:
                data = json.loads(text or "")
            except ValueError:
                outcome, err = "error", "the response body is not JSON"
        extra_usd = maybe_billed * worst
        if maybe_billed:
            res.meta["possibly_billed_retries"] = maybe_billed
        if outcome == "ok":
            res.raw = data
            usage = parse_usage((data or {}).get("usage"))
            choice = ((data or {}).get("choices") or [{}])[0]
            res.content, res.reasoning = split_message(choice.get("message") or {})
            res.finish_reason = choice.get("finish_reason")
            if usage is None:
                res.outcome = "no_usage"
                res.error = "response without a usage field"
                res.cost_usd, res.cost_source = worst, "reservation"
                self.ledger.settle(rid, worst + extra_usd, outcome="no_usage", model=model, possibly_billed_usd=extra_usd,
                                   stop_reason=f"{model}: a response came back without a usage field")
                raise ProviderStopped(f"{self.provider}: response without usage; provider stopped")
            res.usage = usage
            res.cost_usd, res.cost_source = price_usage(usage, price)
            res.ok, res.outcome = True, "ok"
            self.ledger.settle(rid, res.cost_usd + extra_usd, outcome="ok", model=model, usage=usage,
                               possibly_billed_usd=extra_usd,
                               cost_source=res.cost_source, seconds=res.seconds, attempts=res.attempts)
            return res
        res.error, res.outcome = err, outcome
        res.cost_usd, res.cost_source = worst, "reservation"
        settle_outcome = outcome  # error, rate_limited, quota or content_refused
        self.ledger.settle(rid, worst + extra_usd, outcome=settle_outcome, model=model, error=err, attempts=res.attempts,
                           possibly_billed_usd=extra_usd)
        if outcome == "quota":
            self.ledger.stop(f"{model}: insufficient quota ({utc_now()})")
        return res
