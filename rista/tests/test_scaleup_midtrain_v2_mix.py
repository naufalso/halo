import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import scaleup_midtrain_v2_mix as mix


def corpus_row(rid, source="nvd", form="lesson", title="CVE-2020-1", text="Body."):
    return {"id": rid, "source": source, "source_id": "x", "form": form, "title": title, "text": text}


def test_clean_title_web_and_other():
    t = "001c215f3fc132db-1: UNC4393 Goes Gently into the SILENTNIGHT | Google Cloud Blog"
    assert mix.clean_title(t, "web:cloud.google.com") == "UNC4393 Goes Gently into the SILENTNIGHT"
    assert mix.clean_title("Operation X - Part 2", "web:a.com") == "Operation X - Part 2"
    assert mix.clean_title("A | B", "nvd") == "A | B"


def test_drop_ids_formats(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text('"seed_id": "nist_text:train-0"\nweb_cti:abc\n\n')
    assert mix.load_drop_ids(p) == {"nist_text:train-0", "web_cti:abc"}


def test_main(tmp_path):
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    rows = [corpus_row("nist_text:train-0|qa|0", source="nist_cybersecurity_training", form="qa"),
            corpus_row("nvd_cve:CVE-2020-1|lesson|0"),
            corpus_row("web_tier2:ab-0|synthesis|0", source="web:x.com", form="synthesis",
                       title="00000000000000ab-0: Long Report Title | Site")]
    (cdir / "corpus-00000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    drop = tmp_path / "drop.txt"
    drop.write_text("nist_text:train-0\n")
    gen = tmp_path / "gen.jsonl"
    gen.write_text(json.dumps({"id": "g1", "dataset": "d", "domain": "chat", "license": "l",
                               "messages": [{"role": "user", "content": "hi"},
                                            {"role": "assistant", "content": "hello"}]}) + "\n")
    out = tmp_path / "out"
    mix.main(["--corpus-dir", str(cdir), "--drop-ids", str(drop), "--general", str(gen),
              "--out", str(out), "--shard-rows", "2"])
    rep = json.loads((out / "report.json").read_text())
    assert rep["rows"] == 3
    assert rep["rows_by_part"] == {"corpus": 2, "general": 1}
    got = [json.loads(ln) for f in sorted(out.glob("midtrain-*.jsonl")) for ln in f.read_text().splitlines()]
    syn = next(r for r in got if r["form"] == "synthesis")
    assert syn["title"] == "Long Report Title"
    assert all(r["reasoning_effort"] == "off" and r["messages"][-1]["role"] == "assistant" for r in got)


def test_select_general_share():
    def g(i, d, n):
        return {"id": f"g{i}", "domain": d, "messages": [{"role": "assistant", "content": "x" * n}]}
    gen = [g(i, "chat" if i % 2 else "math", 100) for i in range(20)]
    assert mix.select_general(gen, 1000, None, 42) == gen
    # share 0.5 with 1,000 corpus chars: at most 1,000 general chars, 5 rows per domain
    kept = mix.select_general(gen, 1000, 0.5, 42)
    assert sum(mix.reply_chars(r) for r in kept) <= 1000
    assert {d: sum(r["domain"] == d for r in kept) for d in ("chat", "math")} == {"chat": 5, "math": 5}
