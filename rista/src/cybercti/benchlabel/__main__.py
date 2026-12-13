"""Kit command line (run through srun, never on the login node).

    python -m cybercti.benchlabel status [--json]
    python -m cybercti.benchlabel models --out DIR             # GET /v1/models per provider (free)
    python -m cybercti.benchlabel smoke --out DIR --voters V1,V2,V3 [--variants plain,json_object]
    python -m cybercti.benchlabel prices --dir PRICES_DIR      # parse the saved price pages
    python -m cybercti.benchlabel export --rows ROWS.jsonl --track-dir D --build B --track A
    python -m cybercti.benchlabel import --filled F.xlsx --rows ROWS.jsonl --out D/review/B [--anchors-csv C]
    python -m cybercti.benchlabel unstop --provider meta --reason "..."   # only on the orchestrator's decision
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cybercti.benchlabel.config import load_config, voter_spec
from cybercti.benchlabel.keys import read_key, redact
from cybercti.benchlabel.ledger import Ledger, LedgerRefusal, utc_now

SMOKE_MESSAGES = [
    {"role": "system", "content": "You label cyber threat intelligence. Reply with one JSON object only."},
    {"role": "user", "content": (
        "Source excerpt: \"The actor sent spearphishing emails with malicious Word attachments.\"\n"
        "Question: which MITRE ATT&CK technique does the excerpt describe?\n"
        "Reply as {\"technique\": \"<ID>\", \"evidence\": [{\"kind\": \"quote\", \"text\": \"<exact span>\"}]}")},
]


def cmd_status(a: argparse.Namespace, cfg: dict) -> None:
    rows = [Ledger.from_config(cfg, p).status() for p in cfg["providers"]]
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    for s in rows:
        print(f"{s['provider']:8s} cap {s['cap']:7.2f}  settled {s['settled']:8.4f}  open {s['open_reservations']:3d} "
              f"({s['open_usd']:.4f})  headroom {s['headroom']:8.4f}  calls {s['calls']}  "
              f"errors/window {s['errors_in_window']}/{s['window']}  stopped {s['stopped'] or '-'}")
        for t, v in s["tracks"].items():
            print(f"    track {t:8s} cap {v['cap']:6.2f}  settled {v['settled']:8.4f}  open {v['open']:7.4f}  headroom {v['headroom']:8.4f}")


def cmd_models(a: argparse.Namespace, cfg: dict) -> None:
    from openai import OpenAI

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, p in cfg["providers"].items():
        if a.providers and name not in a.providers.split(","):
            continue
        rec = {"provider": name, "url": p["base_url"].rstrip("/") + "/models", "fetched_utc": utc_now()}
        try:
            cl = OpenAI(base_url=p["base_url"], api_key=read_key(p["key_env"], cfg.get("env_file")), max_retries=1,
                        timeout=60)
            r = cl.models.with_raw_response.list()
            rec["http"] = r.http_response.status_code
            try:
                rec["body"] = json.loads(r.http_response.text)
            except ValueError:
                rec["body_text"] = redact(r.http_response.text[:2000])
        except Exception as exc:  # noqa: BLE001
            rec["http"] = getattr(exc, "status_code", None)
            rec["error"] = redact(f"{type(exc).__name__}: {exc}")[:500]
        with open(out / f"{name}_models.json", "x", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        ids = [m.get("id") for m in (rec.get("body") or {}).get("data", [])] if isinstance(rec.get("body"), dict) else []
        print(name, rec.get("http"), len(ids), "models", rec.get("error", ""))


def cmd_smoke(a: argparse.Namespace, cfg: dict) -> None:
    from cybercti.benchlabel.client import ProviderClient

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clients: dict[str, ProviderClient] = {}
    summary = []
    for voter in a.voters.split(","):
        spec = voter_spec(cfg, voter)
        prov = spec["provider"]
        if prov not in clients:
            clients[prov] = ProviderClient(cfg, prov, a.track)
        for variant in a.variants.split(","):
            s = dict(spec)
            if variant == "json_object":
                s["params"] = {**(spec.get("params") or {}), "response_format": {"type": "json_object"}}
            row = {"voter": voter, "provider": prov, "model": spec["model"], "variant": variant,
                   "date_utc": utc_now(), "max_tokens": a.max_tokens, "params": s.get("params"),
                   "extra_body": s.get("extra_body")}
            try:
                res = clients[prov].call(s, SMOKE_MESSAGES, max_tokens=a.max_tokens, meta={"purpose": "smoke"})
                parsed = None
                try:
                    txt = (res.content or "").strip()
                    if txt.startswith("```"):
                        txt = txt.strip("`").split("\n", 1)[-1]
                    parsed = json.loads(txt)
                except (json.JSONDecodeError, ValueError):
                    pass
                row.update(ok=res.ok, outcome=res.outcome, error=res.error, seconds=res.seconds, attempts=res.attempts,
                           usage=res.usage, cost_usd=round(res.cost_usd, 6), cost_source=res.cost_source,
                           reserved_usd=round(res.reserved_usd, 6), finish_reason=res.finish_reason,
                           json_ok=isinstance(parsed, dict), parsed=parsed, content=(res.content or "")[:1000],
                           reasoning_chars=len(res.reasoning or ""),
                           raw_usage=(res.raw or {}).get("usage"), raw_message_keys=sorted(
                               (((res.raw or {}).get("choices") or [{}])[0].get("message") or {}).keys()),
                           ratelimit_headers=res.meta.get("ratelimit_headers"))
                with open(out / f"raw_{voter}_{variant}.json", "x", encoding="utf-8") as fh:
                    json.dump(res.raw, fh, indent=1)
            except LedgerRefusal as exc:
                row.update(ok=False, outcome="refused", error=str(exc))
            summary.append(row)
            print(json.dumps({k: row.get(k) for k in ("voter", "model", "variant", "ok", "outcome", "seconds", "usage",
                                                       "cost_usd", "json_ok", "finish_reason", "error")}), flush=True)
    with open(out / "smoke.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in summary)


def cmd_prices(a: argparse.Namespace, cfg: dict) -> None:
    from cybercti.benchlabel.prices import parse_price_dir

    res = parse_price_dir(Path(a.dir))
    out = Path(a.dir) / f"parsed_prices_{time.strftime('%Y%m%dT%H%M%S')}.json"
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    bad = []
    for m, c in cfg["models"].items():
        got = res.get("direct", {}).get(m)
        if not got:
            bad.append(f"{m}: no parsed direct price")
            continue
        for k in ("input", "output", "cached_input", "cache_write_input"):
            if k in got and k in c and abs(float(got[k]) - float(c[k])) > 1e-9:
                bad.append(f"{m} {k}: yaml {c[k]} page {got[k]}")
    print("yaml check:", "all match" if not bad else bad)
    if bad:
        sys.exit(3)


def cmd_export(a: argparse.Namespace, cfg: dict) -> None:
    from cybercti.benchlabel.sheets import export_review

    print(json.dumps(export_review(a.rows, a.track_dir, a.build, a.track), indent=1))


def cmd_import(a: argparse.Namespace, cfg: dict) -> None:
    from cybercti.benchlabel.review import import_review

    s = import_review(a.filled, a.rows, a.out, anchors_csv=a.anchors_csv)
    print(json.dumps(s, indent=1))


def cmd_unstop(a: argparse.Namespace, cfg: dict) -> None:
    """Clear a provider stop; only after the orchestrator decides so."""
    led = Ledger.from_config(cfg, a.provider)
    moved = led.unstop(a.reason)
    print(json.dumps({"provider": a.provider, "stop_file_moved_to": moved, "status": led.status()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="benchlabel kit")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--json", action="store_true")
    m = sub.add_parser("models")
    m.add_argument("--out", required=True)
    m.add_argument("--providers", default="")
    sm = sub.add_parser("smoke")
    sm.add_argument("--out", required=True)
    sm.add_argument("--voters", required=True)
    sm.add_argument("--variants", default="plain,json_object")
    sm.add_argument("--max-tokens", type=int, default=1024)
    sm.add_argument("--track", default="reserve")
    pr = sub.add_parser("prices")
    pr.add_argument("--dir", required=True)
    e = sub.add_parser("export")
    e.add_argument("--rows", required=True)
    e.add_argument("--track-dir", required=True)
    e.add_argument("--build", required=True)
    e.add_argument("--track", required=True)
    im = sub.add_parser("import")
    im.add_argument("--filled", required=True)
    im.add_argument("--rows", required=True)
    im.add_argument("--out", required=True)
    im.add_argument("--anchors-csv", default=None)
    un = sub.add_parser("unstop")
    un.add_argument("--provider", required=True)
    un.add_argument("--reason", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"status": cmd_status, "models": cmd_models, "smoke": cmd_smoke, "prices": cmd_prices,
     "export": cmd_export, "import": cmd_import, "unstop": cmd_unstop}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
