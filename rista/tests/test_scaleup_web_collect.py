"""Unit tests for the offline helpers of scripts/scaleup_web_collect.py (no network)."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("scaleup_web_collect", ROOT / "scripts" / "scaleup_web_collect.py")
m = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["scaleup_web_collect"] = m  # dataclasses look the module up while the class is built
_spec.loader.exec_module(m)


def test_first_date_formats():
    assert m.first_date("Published 2024-03-05 by CISA") == "2024-03-05"
    assert m.first_date("Release date: March 5, 2024") == "2024-03-01"
    assert m.first_date("no date here") is None


def test_validate_schema():
    schema = m.LINKUP_SCHEMAS["cve_analysis_dossier"]
    good = {"cve_id": "CVE-2021-44228", "product": "Log4j", "impact_summary": "RCE", "mitigations": ["patch"]}
    assert m.validate_schema(good, schema) == []
    bad = {"cve_id": "x", "impact_summary": "y", "mitigations": "patch"}
    errs = m.validate_schema(bad, schema)
    assert "missing:product" in errs and "type:mitigations" in errs
    assert m.validate_schema([], schema) == ["not_an_object"]


def test_ledger_caps_and_persistence(tmp_path):
    p = tmp_path / "ledger.jsonl"
    led = m.Ledger(p, {"firecrawl": 2, "tavily": 1, "linkup": 0.1})
    led.reserve("firecrawl", 1)
    led.record("firecrawl", "/v2/scrape", 1, 200)
    led.record("firecrawl", "/v2/scrape", 1, 200)
    with pytest.raises(m.BudgetExceeded):
        led.reserve("firecrawl", 1)
    again = m.Ledger(p, {"firecrawl": 2, "tavily": 1, "linkup": 0.1})
    assert again.used["firecrawl"] == 2
    with pytest.raises(m.BudgetExceeded):
        again.reserve("linkup", 0.2)


def test_pick_remaining_and_num_fields():
    f = m._num_fields({"success": True, "data": {"remainingCredits": 11219, "planCredits": 12000}})
    assert m.pick_remaining(f, "firecrawl") == 11219
    assert m.pick_remaining(m._num_fields({"balance": 99.5}), "linkup") == 99.5
    assert m.pick_remaining(m._num_fields({"key": {"usage": 7, "limit": None}}), "tavily") == 7
    assert m.pick_remaining({}, "tavily") is None


# ---------------------------------------------------------------------------
# Full mode (pure parts, HTTP mocked; any real network call fails the test)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call in a unit test")

    monkeypatch.setattr(m.urllib.request, "urlopen", boom)


@pytest.mark.parametrize(("path", "post"), [
    ("/2025/07/10/some-post", True),
    ("/2025/7/some-post", True),
    ("/2026/01/02/x", True),
    ("/2026/report", True),
    ("/blog/apt-report-2025-08-15", True),
    ("/2024/Jul/03/2003400753/-1/-1/0/CSA.PDF", False),
    ("/2025/Jul/03/2003400753/-1/-1/0/CSA.PDF", True),
    ("/2025/06/30/x", False),
    ("/2025/apt29", False),  # year only: ambiguous, left to the page checks
    ("/news-events/ics-advisories/icsa-25-181-01", False),  # day 181 of 2025 is June 30
    ("/news-events/ics-advisories/icsa-25-182-01", True),  # July 1
    ("/news-events/cybersecurity-advisories/aa25-200a", True),
    ("/psa/2025/psa250715", True),
    ("/psa/2025/psa250630", False),
    ("/cobalt-strike-team-server", False),
])
def test_url_date_rule(path, post):
    assert m.url_on_or_after_cutoff(path) is post


def test_url_date_ranges_are_ranges():
    assert m.url_date_ranges("/2022/01/24/x")[0] == ("2022-01-24", "2022-01-24")  # most specific first
    assert m.url_date_ranges("/2024/03/x")[0] == ("2024-03-01", "2024-03-31")
    assert m.url_date_ranges("/2025/x") == [("2025-01-01", "2025-12-31")]


def test_normalise_url_and_dedupe():
    a = m.normalise_url("https://www.crowdstrike.com/en-us/blog/getting-the-bacon/?utm_source=x#top")
    b = m.normalise_url("http://crowdstrike.com/blog/Getting-The-Bacon")
    assert a.key == b.key == "crowdstrike.com/blog/getting-the-bacon"
    assert "utm_source" not in a.url and "#" not in a.url
    ja = m.normalise_url("https://cloud.google.com/blog/ja/topics/threat-intelligence/unc2452-merged-into-apt29")
    assert ja.non_english
    hl = m.normalise_url("https://cloud.google.com/blog/topics/threat-intelligence/x?hl=en")
    assert not hl.non_english and hl.key == "cloud.google.com/blog/topics/threat-intelligence/x"
    cands = [
        {"url": "https://unit42.paloaltonetworks.com/cobalt-strike-team-server/", "provider": "tavily",
         "query_id": "group:G0016", "query_rank": 3, "rank": 1, "published_date": None, "title": ""},
        {"url": "https://www.unit42.paloaltonetworks.com/cobalt-strike-team-server", "provider": "linkup",
         "query_id": "technique:T1071", "query_rank": 1, "rank": 0, "published_date": "2023-01-02", "title": ""},
        {"url": "https://www.cisa.gov/news-events/cybersecurity-advisories/aa23-136a", "provider": "firecrawl",
         "query_id": "map:aa23", "query_rank": -1, "rank": 0, "published_date": None, "title": ""},
    ]
    urls, stats = m.url_filter(cands, exclude_keys={"cisa.gov/news-events/cybersecurity-advisories/aa23-136a"})
    assert stats["duplicate_url"] == 1 and stats["unique_urls"] == 2
    rec = urls["unit42.paloaltonetworks.com/cobalt-strike-team-server"]
    assert rec["keep"] and rec["tier"] == "tier2" and set(rec["providers"]) == {"tavily", "linkup"}
    assert rec["published_dates"] == ["2023-01-02"]
    # Tavily and Linkup discovery carries the pre-cutoff end date; Firecrawl map does not.
    disc = [{"provider": "firecrawl", "query_id": "map:x", "query_rank": -1,
             "results": [{"url": "https://securelist.com/a/1/", "rank": 0}]},
            {"provider": "tavily", "query_id": "group:G1", "query_rank": 5,
             "results": [{"url": "https://securelist.com/a/1", "rank": 2}]},
            {"provider": "firecrawl", "query_id": "map:y", "query_rank": -1,
             "results": [{"url": "https://securelist.com/b/2/", "rank": 1}]}]
    pilot = [{"module": "B", "url": "https://securelist.com/c/3/"}, {"module": "A", "url": "https://securelist.com/d/4/"}]
    bu, _ = m.url_filter(m.collect_candidates(disc, pilot), set())
    assert bu["securelist.com/a/1"]["date_bounded"] and not bu["securelist.com/b/2"]["date_bounded"]
    assert bu["securelist.com/c/3"]["date_bounded"] and not bu["securelist.com/d/4"]["date_bounded"]
    assert urls["cisa.gov/news-events/cybersecurity-advisories/aa23-136a"]["reason"] == "already_fetched_cisa_aa"


@pytest.mark.parametrize(("url", "reason"), [
    ("https://www.cisa.gov/news-events/ics-advisories/icsa-24-011-01", "kept"),
    ("https://www.cisa.gov/news-events/ics-advisories", "listing_or_off_whitelist_path"),
    ("https://www.cisa.gov/news-events/ics-advisories/icsa-25-200-01", "url_date_on_or_after_cutoff"),
    ("https://www.ic3.gov/PSA/2024/PSA240123", "kept"),
    ("https://www.ic3.gov/PSA", "listing_or_off_whitelist_path"),
    ("https://www.microsoft.com/en-us/security/blog/2023/05/24/volt-typhoon-targets/", "kept"),
    ("https://www.microsoft.com/en-us/microsoft-365/business", "off_whitelist_path"),
    ("https://www.microsoft.com/en-us/security/blog/tag/ransomware/", "listing_tag_or_author_page"),
    ("https://thedfirreport.com/2022/01/24/cobalt-strike-a-defenders-guide-part-2/", "kept"),
    ("https://thedfirreport.com/author/dfir/", "listing_tag_or_author_page"),
    ("https://thedfirreport.com/2025/08/01/new-case/", "url_date_on_or_after_cutoff"),
    ("https://securelist.com/category/apt-reports/", "listing_tag_or_author_page"),
    ("https://securelist.com/", "listing_tag_or_author_page"),
    ("https://securelist.com/some-apt-report/112233/", "kept"),
    ("https://cloud.google.com/blog/ja/topics/threat-intelligence/x", "non_english_locale"),
    ("https://evil.example.com/blog/x", "off_whitelist_domain"),
    ("https://notunit42.paloaltonetworks.com.evil.io/x", "off_whitelist_domain"),
    ("https://unit42.paloaltonetworks.com/wp-content/uploads/x.png", "file_type"),
])
def test_classify_url(url, reason):
    assert m.classify_url(url)["reason"] == reason


def test_decide_date_cascade():
    pre = "Body text without dates."
    d = m.decide_date(["Mon, 15 Jan 2024 10:00:00 GMT"], "/x", pre)
    assert d["date"] == "2024-01-15" and d["date_source"] == "provider" and d["post_reason"] is None
    d = m.decide_date([], "/2022/01/24/post", pre)
    assert d["date"] == "2022-01-24" and d["date_source"] == "url"
    d = m.decide_date([], "/2025/post", "**Published:** March 3, 2025\n\nText.")
    assert d["date"] == "2025-03-03" and d["date_source"] == "text_label"
    d = m.decide_date([], "/2025/post", "On March 3, 2024 the actor moved.")  # unlabelled: no proof of before
    assert d["date"] is None and d["post_reason"] is None
    d = m.decide_date([], "/2024/02/01/post", "Updated August 2, 2025 with new IOCs.")
    assert d["post_reason"] == "text_date_on_or_after_cutoff"
    d = m.decide_date(["2025-07-03T00:00:00Z"], "/x", pre)
    assert d["post_reason"] == "provider_date_on_or_after_cutoff"
    d = m.decide_date([], "/news-events/ics-advisories/icsa-24-011-01", "Release Date\n\nJanuary 11, 2024")
    assert d["date"] == "2024-01-11" and d["date_source"] == "url"
    assert m.labeled_date("Posted on 5 June 2023 by the team") == ("2023-06-05", "2023-06-05")
    assert m.text_date_ranges("in July 2025")[0][:2] == ("2025-07-01", "2025-07-31")


def test_strip_boilerplate_keeps_body():
    md = ("[Skip to main content](#main)\n\n![logo](x.svg)\n\n* [Products](#)\n* [Pricing](/pricing)\n\n"
          "# Real title\n\nThe actor used [Cobalt Strike](https://x/y) beacons for command and control.\n\n"
          "```\nshellcode here\n```\n\n" + "Analysis paragraph. " * 60 + "\n\n## Related posts\n\n"
          "New post from August 12, 2025\n")
    out = m.strip_boilerplate(md)
    assert "Skip to" not in out and "Products" not in out and "shellcode" not in out
    assert "The actor used Cobalt Strike beacons" in out
    assert "August 12, 2025" not in out


def test_chunk_words():
    para = " ".join(["word"] * 400)
    text = "\n\n".join([para] * 10)  # 4,000 words
    chunks = m.chunk_words(text)
    sizes = [len(c.split()) for c in chunks]
    assert sum(sizes) == 4000 and max(sizes) <= m.CHUNK_MAX_WORDS
    assert sizes == [1200, 1200, 1200, 400]
    one = " ".join(["Sentence number one is here."] * 700)  # one 3,500-word paragraph
    sizes = [len(c.split()) for c in m.chunk_words(one)]
    assert sum(sizes) == 3500 and max(sizes) <= m.CHUNK_WORDS
    tail = "\n\n".join([" ".join(["w"] * 1400), " ".join(["w"] * 200)])
    assert len(m.chunk_words(tail)) == 1  # short tail merged
    assert m.chunk_words("short text") == ["short text"]


def test_spend_ledger_caps_and_crash_safety(tmp_path):
    p = tmp_path / "ledger.jsonl"
    caps = {"firecrawl": 10, "tavily": 5, "linkup": 1.0}
    led = m.SpendLedger(p, caps, {"firecrawl": 3, "tavily": 5, "linkup": 1.0})
    h = led.hold("tavily", 4, "/extract")
    led.settle(h, 1.0, 200)
    assert led.used["tavily"] == pytest.approx(1.0) and led.run_used["tavily"] == pytest.approx(1.0)
    for _ in range(3):
        led.hold("firecrawl", 1, "/v2/scrape")  # never settled: counted at the estimate
    with pytest.raises(m.BudgetExceeded, match="tranche"):
        led.hold("firecrawl", 1, "/v2/scrape")
    with pytest.raises(m.BudgetExceeded, match="stage limit"):
        led.hold("tavily", 1, "/search", run_limit=1.5)
    again = m.SpendLedger(p, caps, {"firecrawl": 100, "tavily": 100, "linkup": 100})
    assert again.used["firecrawl"] == pytest.approx(3.0) and again.used["tavily"] == pytest.approx(1.0)
    assert again.run_used["tavily"] == 0.0
    with pytest.raises(m.BudgetExceeded, match="provider cap"):
        again.hold("tavily", 4.5, "/extract")
    # The pilot ledger format (one line per call) is read the same way.
    p2 = tmp_path / "pilot.jsonl"
    p2.write_text('{"provider": "tavily", "endpoint": "/search", "cost": 1.0}\n{"provider": "linkup", "cost": 0.05}\n')
    one = {"firecrawl": 1, "tavily": 1, "linkup": 1}
    pl = m.SpendLedger(p2, one, one)
    assert pl.used["tavily"] == 1.0 and pl.used["linkup"] == 0.05


def _run(path, caps=None, run_caps=None):
    caps = caps or {"firecrawl": 100, "tavily": 100, "linkup": 10}
    run_caps = run_caps or dict(caps)
    path.mkdir(parents=True, exist_ok=True)
    led = m.SpendLedger(path / "ledger.jsonl", caps, run_caps)
    return m.Run(led, {"firecrawl": "k", "tavily": "k", "linkup": "k"}, concurrency=1)


def _tasks(n, provider="tavily"):
    return [{"call_key": f"{provider}:tier2:q{i}", "provider": provider, "target": "tier2", "query_id": f"group:G{i}",
             "query_rank": i, "text": f"query {i}"} for i in range(n)]


def test_tavily_usage_missing_stops_module(tmp_path, monkeypatch):
    calls = []

    def fake_http(method, url, key, payload=None, timeout=120, retries=2):
        calls.append(url)
        return 200, {"results": [{"url": "https://securelist.com/a/1/", "title": "t"}]}  # no usage field

    monkeypatch.setattr(m, "http", fake_http)
    run = _run(tmp_path)
    rows = []
    m.discover_tavily(run, _tasks(3), run_limit=50, on_row=rows.append)
    assert len(calls) == 1 and len(rows) == 1
    assert run.stopped["tavily"] == "usage_missing" and not run.active("tavily:extract")
    assert run.ledger.used["tavily"] == pytest.approx(m.TV_SEARCH_EST)
    again = m.SpendLedger(tmp_path / "ledger.jsonl", run.ledger.caps, run.ledger.run_caps)
    assert again.flags["tavily"]["usage_missing"] == 1


def test_tavily_cost_accounting_and_cap_stop(tmp_path, monkeypatch):
    def fake_http(method, url, key, payload=None, timeout=120, retries=2):
        if url == m.TV_EXTRACT:
            res = [{"url": u, "raw_content": "x" * 700} for u in payload["urls"][:-1]]
            return 200, {"results": res, "failed_results": [{"url": payload["urls"][-1]}],
                         "usage": {"credits": 1}}
        return 200, {"results": [], "usage": {"credits": 1}}

    monkeypatch.setattr(m, "http", fake_http)
    run = _run(tmp_path / "a", run_caps={"firecrawl": 100, "tavily": 3, "linkup": 10})
    rows = []
    m.discover_tavily(run, _tasks(5), run_limit=2, on_row=rows.append)  # discovery share: 2 credits
    assert len(rows) == 2 and run.ledger.run_used["tavily"] == pytest.approx(2.0)
    assert "stage limit" in run.stopped["tavily:search"] and run.active("tavily:extract")
    recs = [{"key": f"securelist.com/p{i}", "url": f"https://securelist.com/p{i}/", "tier": "tier2",
             "domain": "securelist.com"} for i in range(8)]
    pages, atts = [], []

    def on_pages(p, a):
        pages.extend(p)
        atts.extend(a)

    # 8 URLs reserve 2 credits, but only 1 credit of the tranche is left: nothing is sent.
    m.extract_tavily(run, recs, on_pages)
    assert pages == [] and "tranche cap" in run.stopped["tavily:extract"]
    assert run.ledger.run_used["tavily"] <= 3 + 1e-9
    run2 = _run(tmp_path / "b")
    m.extract_tavily(run2, recs[:5], on_pages)
    assert len(pages) == 4 and sum(a["result"] == "failed" for a in atts) == 1
    assert run2.ledger.used["tavily"] == pytest.approx(1.0)  # actual usage.credits, not the estimate


def test_linkup_uses_searchresults_and_list_price(tmp_path, monkeypatch):
    seen = {}

    def fake_http(method, url, key, payload=None, timeout=120, retries=2):
        seen.update(payload)
        return 200, {"results": [{"type": "text", "name": "n", "url": "https://redcanary.com/blog/x/",
                                  "content": "c" * 3000}]}

    monkeypatch.setattr(m, "http", fake_http)
    run = _run(tmp_path)
    rows = []
    m.discover_linkup(run, _tasks(2, "linkup"), price=m.LU_USD_PER_SEARCH, on_row=rows.append)
    assert seen["outputType"] == "searchResults" and seen["toDate"] == "2025-06-30"
    assert "structuredOutputSchema" not in seen
    assert m.LU_USD_PER_SEARCH == 0.01 and run.ledger.used["linkup"] == pytest.approx(0.02)
    assert rows[0]["results"][0]["content_chars"] == 3000


def test_build_queries_excludes_held_out_and_interleaves():
    groups = [("G0016", "APT29", ["APT29", "Cozy Bear", "NOBELIUM"]), ("G0007", "APT28", ["APT28"])]
    techs = [("T1059", "Command and Scripting Interpreter", None),
             ("T1059.001", "PowerShell", "Command and Scripting Interpreter")]
    cves = [("CVE-2021-44228", True), ("CVE-2020-0001", False), ("CVE-2019-0002", True)]
    capecs = [("CAPEC-66", "SQL Injection")]
    cwes = [("CWE-79", "Cross-site Scripting")]
    held = {"CVE-2021-44228"}
    qs = m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42)
    assert not any("CVE-2021-44228" in q["text"] or q["entity_id"] == "CVE-2021-44228" for q in qs)
    assert {q["kind"] for q in qs[:11]} == {"group", "technique", "cve", "capec", "cwe"}
    assert qs == m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42)
    assert [q["entity_id"] for q in qs if q["kind"] == "cve"] == ["CVE-2019-0002", "CVE-2020-0001"]  # KEV first
    assert [q["entity_id"] for q in qs if q["kind"] == "technique"] == ["T1059", "T1059.001"]
    assert len(m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42, max_queries=3)) == 3
    assert [q["rank"] for q in qs] == list(range(len(qs)))
    assert {t["call_key"].split(":")[0] for t in m.discovery_tasks(qs)} == {"tavily", "linkup"}


def test_second_block_keeps_first_block_and_scrubs_held_out():
    groups = [("G0016", "APT29", ["APT29", "Cozy Bear"]), ("G0007", "APT28", ["APT28"])]
    techs = [("T1059", "Command and Scripting Interpreter", None)]
    cves = [("CVE-2021-44228", True), ("CVE-2020-0001", False), ("CVE-2019-0002", True)]
    capecs = [("CAPEC-66", "SQL Injection")]
    cwes = [("CWE-79", "Cross-site Scripting")]
    held = {"CVE-2021-44228", "CVE-2018-1111"}
    old = m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42)
    software = [("S0154", "Cobalt Strike", ["Cobalt Strike"], "tool"),
                ("S0266", "TrickBot", ["TrickBot", "Totbrick", "TSPY_TRICKLOAD"], "malware")]
    campaigns = [("C0024", "SolarWinds Compromise", ["SolarWinds Compromise", "UNC2452"])]
    cves_train = [("CVE-2018-1111", 9, 20), ("CVE-2017-0144", 2, 3), ("CVE-2016-5195", 5, 4),
                  ("CVE-2019-0002", 7, 9), ("CVE-2015-0001", 0, 12), ("CVE-2015-0002", 0, 30)]
    qs = m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42, software=software,
                         campaigns=campaigns, cves_train=cves_train)
    # The first block (qid, text, rank) is unchanged, and the second block is ranked after it.
    assert qs[: len(old)] == old
    assert {q["kind"] for q in qs[len(old):]} == {"software", "campaign", "cve_cti", "cve_top"}
    # Held-out and already-queried CVEs never become a query; more references first.
    assert [q["entity_id"] for q in qs if q["kind"] == "cve_cti"] == ["CVE-2016-5195", "CVE-2017-0144"]
    assert [q["entity_id"] for q in qs if q["kind"] == "cve_top"] == ["CVE-2015-0002", "CVE-2015-0001"]
    assert not any("CVE-2018-1111" in q["text"] for q in qs)
    assert all(q["entity_id"] not in held for q in qs if q["kind"] in m.CVE_KINDS)
    text = {q["entity_id"]: q["text"] for q in qs}
    assert text["S0266"].startswith("TrickBot (also known as Totbrick, TSPY_TRICKLOAD) malware analysis")
    assert text["S0154"].startswith("Cobalt Strike tool used by threat actors")
    assert text["C0024"].startswith("SolarWinds Compromise (also known as UNC2452) campaign")
    # The new kinds are Tavily only (Tier-2 and Tier-1), so the Linkup cap is not drawn on.
    new = m.discovery_tasks([q for q in qs if q["rank"] >= len(old)])
    assert {t["provider"] for t in new} == {"tavily"} and {t["target"] for t in new} == {"tier1", "tier2"}
    assert {t["target"] for t in new if t["query_id"].startswith("cve_top:")} == {"tier2"}
    assert {t["call_key"] for t in m.discovery_tasks(old)} <= {t["call_key"] for t in m.discovery_tasks(qs)}
    # --query-kinds keeps the ranks of the full list.
    only = m.build_queries(groups, techs, cves, capecs, cwes, held, seed=42, software=software,
                           campaigns=campaigns, cves_train=cves_train, kinds=["software"])
    assert [q["qid"] for q in only] == [q["qid"] for q in qs if q["kind"] == "software"]
    assert [q["rank"] for q in only] == [q["rank"] for q in qs if q["kind"] == "software"]


def test_query_kinds_flag_and_plan_by_kind(tmp_path, monkeypatch):
    fake = _FakeApis()
    argv = _full_argv(tmp_path, monkeypatch, fake)
    lc = m.load_context(None)
    lc["entries"].update({"software": [("S0002", "Mimikatz", ["Mimikatz"], "tool")],
                          "cves_train": [("CVE-2017-0144", 3, 5), ("CVE-2021-44228", 9, 99)]})
    _main(argv + ["--dry-run", "--query-kinds", "software,cve_cti"])
    plan = json.loads((tmp_path / "out" / "dry_run_plan.json").read_text())
    assert plan["queries_by_kind"] == {"software": 1, "cve_cti": 1}  # the held-out CVE is dropped
    assert plan["pending_tavily_search_by_kind_target"] == {"cve_cti:tier1": 1, "cve_cti:tier2": 1,
                                                            "software:tier1": 1, "software:tier2": 1}
    assert plan["pending_discovery_calls"]["linkup_search"] == 0
    assert sum(fake.calls.values()) == 0
    with pytest.raises(SystemExit):
        m.main(argv + ["--dry-run", "--query-kinds", "nope"])


class _FakeIndex:
    def __init__(self, bad: str = "") -> None:
        self.bad = bad

    def matches(self, text):
        return ["t04_test.jsonl"] if self.bad and self.bad in text else []


def _cc(index=None, **kw):
    return m.CheckContext(cutoff="2025-07-01", held_out={"CVE-2021-44228"},
                          cve_ok=lambda c: c not in {"CVE-2021-44228"} and int(c.split("-")[1]) < 2025,
                          post_attack_ids={"TA0112", "T1690"}, index=index or _FakeIndex(), authorship=None, **kw)


def _page(body, url="https://thedfirreport.com/2022/01/24/case/", tier="tier2"):
    nu = m.normalise_url(url)
    return {"key": nu.key, "url": url, "tier": tier, "domain": nu.host, "provider": "tavily_extract",
            "text": "# Case\n\n" + body, "provider_dates": []}


def test_check_page_reasons():
    body = "The intrusion began with a phishing email and moved laterally over RDP. " * 20
    ok = m.check_page(_page(body), _cc())
    assert ok["ok"] and ok["date"] == "2022-01-24"
    assert m.check_page(_page("too short"), _cc())["reason"] == "short_main_text"
    assert m.check_page(_page(body + " CVE-2025-99999 was used."), _cc())["reason"] == "post_cutoff_cve"
    assert m.check_page(_page(body + " Technique T1690 applies."), _cc())["reason"] == "post_cutoff_attack_id"
    assert m.check_page(_page(body + " Tactic TA0112."), _cc())["reason"] == "post_cutoff_attack_id"
    hit = m.check_page(_page(body + " unique benchmark sentence"), _cc(_FakeIndex("unique benchmark sentence")))
    assert hit["reason"] == "ngram_overlap_benchmark_or_test" and hit["overlap_files"] == ["t04_test.jsonl"]
    und = m.check_page(_page(body, url="https://securelist.com/some-report/1234/"), _cc())
    assert und["reason"] == "undated_tier2" and und["undated"]
    kept = m.check_page(_page(body, url="https://securelist.com/some-report/1234/"), _cc(keep_undated_tier2=True))
    assert kept["ok"] and kept["undated"]
    jp = m.check_page(_page("これは日本語の記事です。" * 100), _cc())
    assert jp["reason"] == "non_english"


def test_held_out_cve_sentences_are_scrubbed_before_ngram_check():
    body = "The intrusion began with a phishing email and moved laterally over RDP. " * 20
    page = _page(body + "\n\nThe actor exploited CVE-2021-44228 on the web server. Patching stopped it.")
    page["title"] = "Case on CVE-2021-44228"
    res = m.check_page(page, _cc())
    assert res["ok"] and res["held_out_cve_sentences_removed"] == 1
    assert "CVE-2021-44228" not in res["text"] and "Patching stopped it." in res["text"]
    assert "CVE-2021-44228" not in res["title"]
    seeds = m.make_seeds(page, res, set(), set())
    assert seeds and not any("CVE-2021-44228" in s["text"] or "CVE-2021-44228" in s["title"] for s in seeds)
    # Too little main text left after the scrub: the page is dropped.
    short = _page("Short lead line. " * 10 + "\n\n" + "CVE-2021-44228 was exploited widely by many actors. " * 12)
    assert m.check_page(short, _cc())["reason"] == "short_after_held_out_cve_scrub"
    # Loose spellings (non-breaking hyphen, spaces, en dash) are scrubbed too; no held-out ID survives.
    for spelled in ("CVE‑2021‑44228", "CVE 2021 44228", "cve–2021–44228", "CVE-2021-44228"):
        p = _page(body + f"\n\nThe actor exploited {spelled} on the web server. Patching stopped it.")
        p["title"] = f"Notes on {spelled}"
        r = m.check_page(p, _cc())
        assert r["ok"] and r["held_out_cve_sentences_removed"] == 1, spelled
        assert not m.cve_ids(r["text"] + " " + r["title"]) & {"CVE-2021-44228"}, spelled
        assert "44228" not in r["text"] and "44228" not in r["title"], spelled
    # The 13-gram check runs on the scrubbed text: overlap only in a removed sentence does not drop.
    bad = "CVE-2021-44228 was exploited in the unique benchmark sentence."
    res = m.check_page(_page(body + " " + bad), _cc(_FakeIndex("unique benchmark sentence")))
    assert res["ok"]
    res = m.check_page(_page(body + " Also the unique benchmark sentence."), _cc(_FakeIndex("unique benchmark sentence")))
    assert res["reason"] == "ngram_overlap_benchmark_or_test"


def test_undated_kept_when_discovery_was_date_bounded():
    body = "The intrusion began with a phishing email and moved laterally over RDP. " * 20
    url = "https://securelist.com/some-report/1234/"
    bounded = {**_page(body, url=url), "date_bounded": True}
    res = m.check_page(bounded, _cc())
    assert res["ok"] and res["undated"] and res["undated_kept_by"] == "date_bounded_discovery"
    assert m.check_page(bounded, _cc(strict_undated=True))["reason"] == "undated_tier2"
    assert m.check_page({**bounded, "date_bounded": False}, _cc())["reason"] == "undated_tier2"
    for late, reason in (("Seen again on August 3, 2025.", "text_date_on_or_after_cutoff"),
                         ("Activity continued in July 2025.", "text_date_on_or_after_cutoff"),
                         ("Seen again on 2025-07-01.", "text_date_on_or_after_cutoff"),
                         ("The 2026 campaign reused it.", "text_year_after_cutoff_year"),
                         ("Seen again in 2027 and later.", "text_year_after_cutoff_year")):
        page = {**_page(body + " " + late, url=url), "date_bounded": True}
        assert m.check_page(page, _cc())["reason"] == reason, late
    # A later date anywhere counts, not only the first date in the text.
    page = {**_page("Seen on March 3, 2024. " + body + " Updated December 1, 2025.", url=url), "date_bounded": True}
    assert m.check_page(page, _cc())["reason"] == "text_date_on_or_after_cutoff"
    page = {**_page(body, url="https://research.checkpoint.com/2026/x"), "date_bounded": True}
    assert m.check_page(page, _cc())["reason"] == "url_date_on_or_after_cutoff"
    # Sizes and key lengths are not years.
    page = {**_page(body + " It sent 2048-byte chunks with a 4096 key, then 2030-bit blocks and 2032 bytes."
                    " It listened on port 2030 and 10.0.0.1:2031, and exploited CVE-2019-2030.", url=url),
            "date_bounded": True}
    assert m.check_page(page, _cc())["ok"]
    # A sentence about copyright infringement is content, not a footer.
    lure = "The lure was a copyright infringement notice sent in 2026."
    page = {**_page(body + "\n\n" + lure, url=url), "date_bounded": True}
    assert m.check_page(page, _cc())["reason"] == "text_year_after_cutoff_year"
    # A copyright footer year is boilerplate, not a post-cutoff date.
    page = {**_page(body + "\n\nCopyright © 2026 Kaspersky. All rights reserved.", url=url), "date_bounded": True}
    assert m.check_page(page, _cc())["ok"]


def test_tier1_authorship_filter_on_joint_page():
    body = ("This joint Cybersecurity Advisory is co-authored by CISA, FBI and the UK National Cyber Security "
            "Centre (NCSC-UK).\n\n" + "Defenders should patch now. " * 40)
    page = _page(body, url="https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-131a", tier="tier1")
    cc = _cc()
    cc.authorship = m.tier1_authorship
    assert m.check_page(page, cc)["reason"] == "tier1_not_us_gov_only"


def test_make_seeds_tags_and_license():
    body = "The actor used PowerShell (T1059.001) and a backdoor. " * 300
    t2 = _page(body)
    seeds = m.make_seeds(t2, m.check_page(t2, _cc()), pre_tactics={"TA0002"}, post_attack_ids={"T1690"})
    assert seeds and all(s["kind"] == "web_tier2" and s["source_tier"] == "tier2_synthesized"
                         and s["license"] == "tier2_local_synthesis_only" for s in seeds)
    assert "T1059" in seeds[0]["allowed_ids"] and seeds[0]["date"] == "2022-01-24"
    need = {"seed_id", "kind", "source", "source_id", "title", "text", "own_ids", "record_ids", "related_ids",
            "date", "license", "allowed_ids", "n_words", "source_tier"}
    assert need <= set(seeds[0])
    t1 = _page(body, url="https://www.cisa.gov/news-events/ics-advisories/icsa-24-011-01", tier="tier1")
    s1 = m.make_seeds(t1, m.check_page(t1, _cc()), set(), set())
    assert s1[0]["kind"] == "web_tier1" and s1[0]["license"] == "us_gov" and s1[0]["source_tier"] == "tier1"


def test_plan_calls_for_a_tranche(tmp_path):
    led = m.SpendLedger(tmp_path / "l.jsonl", m.FULL_DEFAULT_CAPS, {"firecrawl": 475, "tavily": 3250, "linkup": 3.75})

    class A:
        tv_discovery_share = 0.35
        linkup_usd_per_search = m.LU_USD_PER_SEARCH

    plan = m.plan_calls(n_maps=19, n_tv=10000, n_lu=10000, queued_urls=0, ledger=led, args=A())["planned"]
    assert plan["firecrawl_map_calls"] == 19 and plan["firecrawl_fallback_scrapes_max"] == 456
    assert plan["tavily_search_calls"] == 1137 and plan["tavily_extract_batches_max"] == 528
    assert plan["linkup_search_calls"] == 375


class _FakeApis:
    """Mocked Firecrawl, Tavily and Linkup endpoints for run_full tests."""

    def __init__(self, extract_error: int | None = None) -> None:
        self.calls: Counter[str] = Counter()
        self.retries: list[int] = []
        self.extracted: list[str] = []
        self.extract_error = extract_error

    def __call__(self, method, url, key, payload=None, timeout=120, retries=2):
        self.calls[url] += 1
        self.retries.append(retries)
        if url == m.FC_MAP:
            return 200, {"links": [{"url": "https://www.cisa.gov/news-events/ics-advisories/icsa-24-011-01"}],
                         "creditsUsed": 1}
        if url == m.TV_SEARCH:
            assert "CVE-2021-44228" not in payload["query"]
            return 200, {"usage": {"credits": 1}, "results": [
                {"url": "https://thedfirreport.com/2022/01/24/case-one/"},
                {"url": "https://thedfirreport.com/2025/08/01/too-new/"},
                {"url": "https://example.com/off-list"}]}
        if url == m.LU_SEARCH:
            return 200, {"results": [{"type": "text", "url": "https://securelist.com/report/1/", "content": "c" * 50}]}
        if url == m.TV_EXTRACT:
            if self.extract_error:
                raise m.HttpError(self.extract_error, "rate limited")
            self.extracted.extend(payload["urls"])
            return 200, {"usage": {"credits": m.tavily_extract_est(len(payload["urls"]))},
                         "results": [{"url": u, "raw_content": "x " * 400} for u in payload["urls"]]}
        raise AssertionError(f"unexpected call {url}")


def _full_argv(tmp_path, monkeypatch, fake):
    import types

    lc = {"ctx": types.SimpleNamespace(raw_dir=tmp_path, catalog_dir=tmp_path), "held_out": {"CVE-2021-44228"},
          "cve_ok": lambda c: True, "pre_tactics": set(), "post_attack_ids": set(), "pre_bundle": "",
          "entries": {"groups": [("G0016", "APT29", ["Cozy Bear"])], "techniques": [],
                      "cves": [("CVE-2021-44228", True), ("CVE-2020-1472", True)], "capecs": [], "cwes": []}}
    monkeypatch.setattr(m, "load_context", lambda args: lc)
    monkeypatch.setattr(m, "http", fake)
    for k in ("FIRECRAWL_API_KEY", "TAVILY_API_KEY", "LINKUP_API_KEY"):
        monkeypatch.setenv(k, "test")
    aa = tmp_path / "aa.jsonl"
    aa.write_text("")
    return ["--mode", "full", "--out-dir", str(tmp_path / "out"), "--fc-cap", "50", "--tv-cap", "50",
            "--lu-cap-usd", "1", "--stages", "discover,filter,extract", "--concurrency", "1",
            "--cisa-advisories", str(aa), "--pilot-docs", str(tmp_path / "none.jsonl")]


def _main(argv):
    with pytest.raises(SystemExit) as ex:
        m.main(argv)
    assert ex.value.code == 0


def test_run_full_order_filter_and_resume(tmp_path, monkeypatch):
    """Discovery, then the URL filter, then extraction of kept URLs only; a rerun repeats nothing."""
    fake = _FakeApis()
    argv = _full_argv(tmp_path, monkeypatch, fake)
    _main(argv)
    assert fake.calls[m.FC_MAP] == len(m.MAP_JOBS) and fake.calls[m.TV_SEARCH] == 4 and fake.calls[m.LU_SEARCH] == 4
    assert set(fake.retries) == {0}  # a paid call is never resent under the same hold
    assert sorted(fake.extracted) == sorted(["https://thedfirreport.com/2022/01/24/case-one/",
                                             "https://securelist.com/report/1/",
                                             "https://www.cisa.gov/news-events/ics-advisories/icsa-24-011-01"])
    led = m.SpendLedger(tmp_path / "out" / "credits_ledger.jsonl", m.FULL_DEFAULT_CAPS, m.FULL_DEFAULT_CAPS)
    assert led.used["tavily"] == pytest.approx(4 + 1) and led.used["firecrawl"] == len(m.MAP_JOBS)
    assert led.used["linkup"] == pytest.approx(4 * m.LU_USD_PER_SEARCH)
    queries = [json.loads(x) for x in (tmp_path / "out" / "queries.jsonl").read_text().splitlines()]
    assert {q["entity_id"] for q in queries} == {"G0016", "CVE-2020-1472"}
    fake.calls.clear()
    _main(argv)
    assert sum(fake.calls.values()) == 0  # every discovery call and extraction is already done
    assert not (tmp_path / "out" / "seeds_tier1.jsonl").exists()


def test_failed_extract_batch_stays_queued_and_skips_fallback(tmp_path, monkeypatch):
    fake = _FakeApis(extract_error=429)
    argv = _full_argv(tmp_path, monkeypatch, fake)
    _main(argv)
    assert fake.calls[m.TV_EXTRACT] == 1 and fake.calls[m.FC_SCRAPE] == 0
    assert not (tmp_path / "out" / m.RAW_DIR / "extract_attempts.jsonl").exists()
    led = m.SpendLedger(tmp_path / "out" / "credits_ledger.jsonl", m.FULL_DEFAULT_CAPS, m.FULL_DEFAULT_CAPS)
    assert led.used["tavily"] == pytest.approx(4 + 1)  # the failed call keeps its estimate
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["errors_this_run"] == {"tavily:429": 1}
    fake.extract_error = None
    fake.calls.clear()
    _main(argv)
    assert fake.calls[m.TV_EXTRACT] == 1 and len(fake.extracted) == 3 and fake.calls[m.TV_SEARCH] == 0


def test_consecutive_errors_stop_and_are_not_done(tmp_path, monkeypatch):
    calls = []

    def fake_http(method, url, key, payload=None, timeout=120, retries=2):
        calls.append(url)
        raise m.HttpError(400, "unknown field includeDomains")

    monkeypatch.setattr(m, "http", fake_http)
    run = _run(tmp_path)
    rows = []
    m.discover_linkup(run, _tasks(8, "linkup"), price=0.006, on_row=rows.append)
    assert len(calls) == 5 and run.stopped["linkup"].startswith("consecutive_errors")
    assert rows and not any(r["done"] for r in rows)
    assert run.ledger.used["linkup"] == pytest.approx(5 * 0.006)
    run2 = _run(tmp_path / "auth")

    def auth_fail(method, url, key, payload=None, timeout=120, retries=2):
        raise m.HttpError(432, "plan limit")

    monkeypatch.setattr(m, "http", auth_fail)
    m.discover_tavily(run2, _tasks(3), run_limit=50, on_row=lambda r: None)
    assert run2.stopped["tavily"] == "http_432" and run2.calls["tavily/search"] == 1


def test_non_json_response_is_an_error_not_a_crash(tmp_path, monkeypatch):
    def bad_json(method, url, key, payload=None, timeout=120, retries=2):
        raise json.JSONDecodeError("Expecting value", "<html>", 0)

    monkeypatch.setattr(m, "http", bad_json)
    run = _run(tmp_path)
    rows = []
    m.discover_tavily(run, _tasks(1), run_limit=50, on_row=rows.append)
    assert rows[0]["status"] == -1 and not rows[0]["done"]
    assert run.ledger.used["tavily"] == pytest.approx(m.TV_SEARCH_EST)
