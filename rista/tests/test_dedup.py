"""Tests for Stage 3 W4 deduplication and contamination reporting."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from cybercti.data.dedup import (
    choose_lsh_params,
    compute_ngram_hashes,
    compute_shingle_hashes,
    extract_substantive_answer,
    extract_user_text,
    find_template_hashes,
    make_minhash_params,
    minhash_signature,
    normalize_exact,
    resolve_input_files,
    run_dedup,
    tokenize_for_ngrams,
    tokens_to_hashes,
)
from cybercti.data.dedup import (
    main as dedup_main,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, load_items, save_items


def _make_item(
    item_id: str,
    user_text: str,
    *,
    task: str = "t12",
    split: str = "train",
    system_text: str = "You are a CTI analyst.",
    answer_payload: dict | None = None,
    extra_user_messages: list[str] | None = None,
) -> Item:
    messages = [ChatMessage(role="system", content=system_text)]
    messages.append(ChatMessage(role="user", content=user_text))
    if extra_user_messages:
        for msg in extra_user_messages:
            messages.append(ChatMessage(role="user", content=msg))
    payload = answer_payload if answer_payload is not None else {"technique": "T1059"}
    return Item(
        id=item_id,
        task=task,
        split=split,
        prompt=messages,
        answer=json.dumps(payload, sort_keys=True),
        meta=ItemMeta(
            source="unit_test",
            source_id=item_id,
            date="2024-01-15" if split != "test" else "2025-08-01",
            license="Apache-2.0",
            generator_version="0.1.0",
            train_ok=split != "test",
        ),
    )


def _unique_words(prefix: str, count: int) -> list[str]:
    return [f"{prefix}w{i:03d}" for i in range(count)]


def test_normalization_and_tokenization() -> None:
    item = _make_item(
        "norm_1",
        "Ｈｅｌｌｏ,   WORLD!\nLine two:   foo_bar-baz.",
        system_text="IGNORE THIS SYSTEM PROMPT",
        extra_user_messages=["Second   user\tmessage!"],
    )
    user_text = extract_user_text(item)
    assert "IGNORE THIS SYSTEM PROMPT" not in user_text
    assert "Second   user\tmessage!" in user_text

    norm = normalize_exact(user_text)
    assert norm == "hello, world! line two: foo_bar-baz. second user message!"

    tokens = tokenize_for_ngrams(user_text)
    assert tokens == [
        "hello",
        "world",
        "line",
        "two",
        "foo",
        "bar",
        "baz",
        "second",
        "user",
        "message",
    ]


def test_substantive_answer_extraction() -> None:
    label_item = _make_item(
        "lbl",
        "Prompt text",
        answer_payload={"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"},
    )
    assert extract_substantive_answer(label_item) is None

    short_rule = _make_item("short_r", "Prompt", answer_payload={"rule": "title: test"})
    assert extract_substantive_answer(short_rule) is None

    long_sigma = (
        "title: Detect Suspicious Encoded PowerShell Execution\n"
        "logsource:\n  category: process_creation\n  product: windows\n"
        "detection:\n  selection:\n    Image|endswith: powershell.exe\n"
        "    CommandLine|contains: -EncodedCommand\n  condition: selection\n"
    )
    rule_item = _make_item(
        "long_r", "Prompt", task="t19", answer_payload={"rule": long_sigma}
    )
    extracted = extract_substantive_answer(rule_item)
    assert extracted is not None
    assert "powershell.exe" in extracted


def test_template_boilerplate_removal_and_streaming_equivalence(tmp_path: Path) -> None:
    boilerplate = " ".join(_unique_words("boilerplate", 25))
    items: list[Item] = []
    # 120 items so >1% DF threshold is int(120 * 0.01) + 1 = 2, floored to max(3, 2) = 3.
    for i in range(120):
        unique_body = " ".join(_unique_words(f"doc{i}_", 15))
        items.append(_make_item(f"tr_{i}", f"{boilerplate} {unique_body}"))

    p = tmp_path / "train_tpl.jsonl"
    save_items(items, p)

    small_stats = find_template_hashes(
        p, ngram=13, shingle_size=5, max_doc_freq=0.01, small_file_limit=500
    )
    stream_stats = find_template_hashes(
        p,
        ngram=13,
        shingle_size=5,
        max_doc_freq=0.01,
        chunk_size=25,
        small_file_limit=50,
    )
    assert small_stats.template_ngrams == stream_stats.template_ngrams
    assert small_stats.template_shingles == stream_stats.template_shingles
    assert small_stats.template_ngrams_dropped == 25 - 13 + 1
    assert small_stats.template_shingles_dropped == 25 - 5 + 1

    # Against item sharing ONLY the boilerplate (plus its own unrelated body) must not flag.
    against_body = " ".join(_unique_words("bench_unique_", 15))
    against_items = [
        _make_item(f"ag_{i}", f"{boilerplate} {against_body}_{i}", split="test")
        for i in range(5)
    ]
    ag_p = tmp_path / "against_tpl.jsonl"
    save_items(against_items, ag_p)

    report = run_dedup(
        train_patterns=[str(p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out",
        workers=1,
        seed=42,
    )
    assert report["totals"]["total_removed"] == 0
    assert report["train_files"][0]["template_ngrams_dropped"] == 13
    assert report["train_files"][0]["template_shingles_dropped"] == 21


def test_exact_prompt_and_substantive_answer_matching(tmp_path: Path) -> None:
    long_sigma = (
        "title: Detect LSASS Memory Dump via Rundll32 Comsvcs\n"
        "logsource:\n  category: process_creation\n  product: windows\n"
        "detection:\n  selection:\n    CommandLine|contains|all:\n"
        "      - comsvcs.dll\n      - MiniDump\n  condition: selection\n"
    )
    ag_items = [
        _make_item(
            "ag_exact",
            "APT29 deployed Cobalt Strike over HTTPS to exfiltrate archived files.",
            split="test",
            system_text="Benchmark sys prompt A",
            answer_payload={"technique": "T1041"},
        ),
        _make_item(
            "ag_label_only",
            "Adversary added a registry Run key for persistence on Windows endpoints.",
            split="test",
            answer_payload={"technique": "T1059"},
        ),
        _make_item(
            "ag_rule",
            "Write a Sigma rule for comsvcs MiniDump LSASS credential access.",
            task="t19",
            split="test",
            answer_payload={"rule": long_sigma},
        ),
    ]
    tr_items = [
        # Exact match despite NFKC/case/whitespace differences and different system prompt.
        _make_item(
            "tr_exact",
            "ａｐｔ２９   deployed  cobalt   strike\nover https to exfiltrate archived files.",
            system_text="Train sys prompt B",
            answer_payload={"technique": "T1041"},
        ),
        # Unrelated prompt sharing only a categorical label {"technique": "T1059"} -> keep.
        _make_item(
            "tr_same_label_diff_prompt",
            "PowerShell downloaded and ran an obfuscated payload from remote storage.",
            answer_payload={"technique": "T1059"},
        ),
        # Completely different prompt wording, but identical substantive Sigma rule answer -> remove.
        _make_item(
            "tr_same_rule_diff_prompt",
            "Generate detection logic covering rundll32 MiniDump memory extraction.",
            task="t19",
            answer_payload={"rule": long_sigma.upper()},
        ),
    ]
    tr_p = tmp_path / "train.jsonl"
    ag_p = tmp_path / "against.jsonl"
    save_items(tr_items, tr_p)
    save_items(ag_items, ag_p)

    report = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out",
        workers=1,
    )
    removed = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in (tmp_path / "out" / "removed_ids.jsonl")
            .read_text()
            .splitlines()
        )
    }
    assert set(removed) == {"tr_exact", "tr_same_rule_diff_prompt"}
    assert removed["tr_exact"]["reason"] == "exact"
    assert removed["tr_exact"]["matched_id"] == "ag_exact"
    assert removed["tr_same_rule_diff_prompt"]["reason"] == "exact_answer"
    assert removed["tr_same_rule_diff_prompt"]["matched_id"] == "ag_rule"
    assert report["totals"]["kept"] == 1


def test_13gram_hit_and_12gram_nonhit(tmp_path: Path) -> None:
    shared_13 = _unique_words("shared13", 13)
    shared_12 = _unique_words("shared12", 12)

    ag_items = [
        _make_item(
            "ag_13",
            " ".join(
                _unique_words("agpre", 8) + shared_13 + _unique_words("agpost", 8)
            ),
            split="test",
        ),
        _make_item(
            "ag_12",
            " ".join(
                _unique_words("ag12pre", 8) + shared_12 + _unique_words("ag12post", 8)
            ),
            split="test",
        ),
    ]
    tr_items = [
        _make_item(
            "tr_hit_13",
            " ".join(
                _unique_words("trpre", 10) + shared_13 + _unique_words("trpost", 10)
            ),
        ),
        _make_item(
            "tr_miss_12",
            " ".join(
                _unique_words("tr12pre", 10) + shared_12 + _unique_words("tr12post", 10)
            ),
        ),
    ]
    tr_p = tmp_path / "tr.jsonl"
    ag_p = tmp_path / "ag.jsonl"
    save_items(tr_items, tr_p)
    save_items(ag_items, ag_p)

    report = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out",
        workers=1,
    )
    removed = [
        json.loads(line)
        for line in (tmp_path / "out" / "removed_ids.jsonl").read_text().splitlines()
    ]
    assert len(removed) == 1
    assert removed[0]["id"] == "tr_hit_13"
    assert removed[0]["reason"] == "ngram"
    assert removed[0]["matched_id"] == "ag_13"
    # ag_13 has 29 - 13 + 1 = 17 unique 13-grams, tr_hit_13 has 33 - 13 + 1 = 21.
    assert removed[0]["score"] == pytest.approx(1.0 / 17.0, abs=1e-5)
    assert report["pairs"][0]["ngram_hits"] == 1


def test_minhash_lsh_near_dup_without_13gram_and_determinism(tmp_path: Path) -> None:
    # 140 unique tokens -> 136 5-gram shingles. Editing indices 35, 70, 105 keeps
    # max contiguous run at 35 (< 36), so 0 shared 36-grams and Jaccard = 121/151 ~= 0.801.
    base_words = _unique_words("mh", 140)
    near_dup_words = list(base_words)
    for idx in (35, 70, 105):
        near_dup_words[idx] = f"edited{idx}"

    # 7 edits spaced by 18 words -> 0 shared 36-grams and Jaccard = 101/171 ~= 0.59 (< 0.8).
    med_sim_words = list(base_words)
    for idx in (18, 36, 54, 72, 90, 108, 126):
        med_sim_words[idx] = f"meddiff{idx}"

    ag_p = tmp_path / "ag_mh.jsonl"
    tr_p = tmp_path / "tr_mh.jsonl"
    save_items([_make_item("ag_mh", " ".join(base_words), split="test")], ag_p)
    save_items(
        [
            _make_item("tr_near", " ".join(near_dup_words)),
            _make_item("tr_med", " ".join(med_sim_words)),
        ],
        tr_p,
    )

    # First check MinHash determinism directly.
    a1, b1 = make_minhash_params(128, 42)
    a2, b2 = make_minhash_params(128, 42)
    assert np.array_equal(a1, a2) and np.array_equal(b1, b2)
    sh = compute_shingle_hashes(tokens_to_hashes(base_words), 5)
    assert np.array_equal(minhash_signature(sh, a1, b1), minhash_signature(sh, a2, b2))
    bands, rows = choose_lsh_params(128, 0.8)
    assert bands * rows <= 128
    assert 1.0 - (1.0 - 0.8**rows) ** bands >= 0.95

    # Ensure zero 36-grams overlap between base and near_dup.
    ng_base, _ = compute_ngram_hashes(tokens_to_hashes(base_words), 36)
    ng_near, _ = compute_ngram_hashes(tokens_to_hashes(near_dup_words), 36)
    assert len(np.intersect1d(ng_base, ng_near)) == 0

    report = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out",
        ngram=36,
        threshold_jaccard=0.8,
        workers=1,
        seed=42,
    )
    removed = [
        json.loads(line)
        for line in (tmp_path / "out" / "removed_ids.jsonl").read_text().splitlines()
    ]
    assert len(removed) == 1
    assert removed[0]["id"] == "tr_near"
    assert removed[0]["reason"] == "minhash"
    assert removed[0]["score"] == pytest.approx(121.0 / 151.0, abs=1e-5)
    assert report["pairs"][0]["minhash_hits"] == 1
    assert report["totals"]["kept"] == 1


def test_within_train_dedup_dev_priority_and_test_routing(tmp_path: Path) -> None:
    # A duplicate spanning dev and train must keep dev and remove train.
    shared_text = "Threat actor used scheduled tasks for persistence across reboot."
    dev_p = tmp_path / "t12_dev.jsonl"
    tr_p = tmp_path / "t12_train.jsonl"
    test_p = tmp_path / "t12_test.jsonl"
    other_tr_p = tmp_path / "t13_train.jsonl"

    save_items([_make_item("dev_1", shared_text, split="dev")], dev_p)
    save_items(
        [
            _make_item("tr_dup_of_dev", shared_text, split="train"),
            _make_item(
                "tr_unique_a",
                "Unique training record alpha for testing.",
                split="train",
            ),
            _make_item(
                "tr_dup_self",
                "Unique training record alpha for testing.",
                split="train",
            ),
            _make_item(
                "tr_hits_own_test",
                "Post-cutoff test record that also leaked into train.",
                split="train",
            ),
        ],
        tr_p,
    )
    save_items(
        [
            _make_item(
                "t12_test_1",
                "Post-cutoff test record that also leaked into train.",
                split="test",
            )
        ],
        test_p,
    )
    save_items(
        [
            _make_item(
                "t13_dup_of_t12",
                "Unique training record alpha for testing.",
                task="t13",
                split="train",
            ),
        ],
        other_tr_p,
    )

    # Pass test_p inside --train to verify automatic routing to against.
    report = run_dedup(
        train_patterns=[str(dev_p), str(tr_p), str(other_tr_p), str(test_p)],
        against_patterns=[],
        out_dir=tmp_path / "out",
        workers=2,
        write_clean=True,
    )
    removed = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in (tmp_path / "out" / "removed_ids.jsonl")
            .read_text()
            .splitlines()
        )
    }
    assert "dev_1" not in removed
    assert removed["tr_dup_of_dev"]["reason"] == "train_exact"
    assert removed["tr_dup_of_dev"]["matched_id"] == "dev_1"
    assert removed["tr_dup_self"]["reason"] == "train_exact"
    assert removed["t13_dup_of_t12"]["reason"] == "train_exact"
    assert removed["tr_hits_own_test"]["reason"] == "exact"
    assert removed["tr_hits_own_test"]["matched_id"] == "t12_test_1"

    # Clean files must exist and load validly with expected counts.
    clean_dev = load_items(tmp_path / "t12_dev.clean.jsonl")
    clean_tr = load_items(tmp_path / "t12_train.clean.jsonl")
    clean_other = load_items(tmp_path / "t13_train.clean.jsonl")
    assert [i.id for i in clean_dev] == ["dev_1"]
    assert [i.id for i in clean_tr] == ["tr_unique_a"]
    assert clean_other == []
    assert report["totals"]["against_items"] == 1
    assert report["totals"]["kept"] == 2


def test_multiprocessing_matches_single_process_and_cli(tmp_path: Path) -> None:
    rng = random.Random(123)
    vocab = [f"tok{i}" for i in range(400)]

    def rand_doc(n: int = 35) -> str:
        return " ".join(rng.choice(vocab) for _ in range(n))

    ag_items = [_make_item(f"ag_{i}", rand_doc(), split="test") for i in range(40)]
    tr_items = [_make_item(f"tr_{i}", rand_doc()) for i in range(60)]
    # Plant 2 duplicates.
    tr_items[5] = _make_item("tr_5", extract_user_text(ag_items[10]))
    tr_items[25] = _make_item("tr_25", extract_user_text(tr_items[1]))

    tr_p = tmp_path / "tr_mp.jsonl"
    ag_p = tmp_path / "ag_mp.jsonl"
    save_items(tr_items, tr_p)
    save_items(ag_items, ag_p)

    r1 = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out1",
        workers=1,
        seed=42,
    )
    r4 = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out4",
        workers=4,
        seed=42,
    )
    assert (tmp_path / "out1" / "removed_ids.jsonl").read_text() == (
        tmp_path / "out4" / "removed_ids.jsonl"
    ).read_text()
    assert r1["totals"] == r4["totals"]
    assert r1["pairs"] == r4["pairs"]
    assert r1["flagged_samples"] == r4["flagged_samples"]

    md_text = (tmp_path / "out4" / "contamination_report.md").read_text()
    assert (
        "| Train file | Against file | Items checked | Exact hits | 13-gram hits | MinHash hits | Removed |"
        in md_text
    )

    # CLI entry point check with glob.
    dedup_main(
        [
            "--train",
            str(tmp_path / "tr_*.jsonl"),
            "--against",
            str(tmp_path / "ag_*.jsonl"),
            "--out-dir",
            str(tmp_path / "out_cli"),
            "--workers",
            "2",
            "--seed",
            "42",
        ]
    )
    assert (tmp_path / "out_cli" / "contamination_report.json").is_file()

    with pytest.raises(FileNotFoundError):
        resolve_input_files([str(tmp_path / "does_not_exist_*.jsonl")])


def test_short_template_boilerplate_bridge_filtered(tmp_path: Path) -> None:
    short_tpl = "output json format claims technique txxxx xxx evidence s1 dossier"
    assert len(tokenize_for_ngrams(short_tpl)) == 10

    ag_items: list[Item] = []
    tr_items: list[Item] = []
    for i in range(20):
        ag_prefix = "Target group: APT28" if i == 0 else f"Target group: GroupA{i}"
        tr_prefix = "Target group: APT28" if i == 0 else f"Target group: GroupB{i}"
        ag_body = " ".join(_unique_words(f"agbody{i}", 20))
        tr_body = " ".join(_unique_words(f"trbody{i}", 20))
        ag_items.append(
            _make_item(
                f"ag_{i}", f"{ag_prefix}\n{short_tpl}\ns1: {ag_body}", split="test"
            )
        )
        tr_items.append(
            _make_item(f"tr_{i}", f"{tr_prefix}\n{short_tpl}\ns1: {tr_body}")
        )

    # Add one genuine 13-gram content match in the body to confirm recall stays intact.
    shared_body = " ".join(_unique_words("realhit", 15))
    tr_items.append(
        _make_item(
            "tr_real_hit",
            f"Target group: Other\n{short_tpl}\ns1: {shared_body} "
            + " ".join(_unique_words("trrest", 10)),
        )
    )
    ag_items.append(
        _make_item(
            "ag_real_hit",
            f"Target group: Else\n{short_tpl}\ns1: {shared_body} "
            + " ".join(_unique_words("agrest", 10)),
            split="test",
        )
    )

    tr_p = tmp_path / "tr_bridge.jsonl"
    ag_p = tmp_path / "ag_bridge.jsonl"
    save_items(tr_items, tr_p)
    save_items(ag_items, ag_p)

    report = run_dedup(
        train_patterns=[str(tr_p)],
        against_patterns=[str(ag_p)],
        out_dir=tmp_path / "out_bridge",
        workers=1,
    )
    removed = [
        json.loads(line)
        for line in (tmp_path / "out_bridge" / "removed_ids.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [r["id"] for r in removed] == ["tr_real_hit"]
    assert report["totals"]["kept"] == 20


def test_verify_manifest_sha256(tmp_path: Path) -> None:
    import hashlib

    from cybercti.data.dedup import verify_manifest_sha256

    bench = tmp_path / "data" / "processed" / "benchmarks"
    bench.mkdir(parents=True)
    good = bench / "a.jsonl"
    good.write_text('{"x": 1}\n')
    other = bench / "b.jsonl"
    other.write_text('{"x": 2}\n')
    sha = hashlib.sha256(good.read_bytes()).hexdigest()
    manifest = tmp_path / "datasets.yaml"
    manifest.write_text(
        "datasets:\n"
        f"- name: a\n  sha256: {sha}\n  local_path: data/processed/benchmarks/a.jsonl\n"
        f"- name: b\n  sha256: {'0' * 64}\n  local_path: data/processed/benchmarks/b.jsonl\n"
    )
    verify_manifest_sha256([good], manifest, root=tmp_path)
    with pytest.raises(ValueError, match="b.jsonl: sha256"):
        verify_manifest_sha256([good, other], manifest, root=tmp_path)
    missing = bench / "c.jsonl"
    missing.write_text("{}\n")
    with pytest.raises(ValueError, match="c.jsonl: no entry"):
        verify_manifest_sha256([missing], manifest, root=tmp_path)


def test_apply_post_dedup_removals_updates_report(tmp_path: Path) -> None:
    from cybercti.data.dedup import apply_post_dedup_removals

    train_p = tmp_path / "t12_train.jsonl"
    save_items(
        [
            _make_item(f"t12_train_{i}", " ".join(_unique_words(f"x{i}", 20)))
            for i in range(4)
        ],
        train_p,
    )
    ag_p = tmp_path / "against.jsonl"
    save_items([_make_item("ag", "unrelated text only", split="test")], ag_p)
    out = tmp_path / "out"
    run_dedup(
        train_patterns=[str(train_p)],
        against_patterns=[str(ag_p)],
        out_dir=out,
        workers=1,
        write_clean=True,
    )
    row = {
        "file": str(train_p),
        "id": "t12_train_1",
        "matched_file": str(ag_p),
        "matched_id": "ag",
        "reason": "answer_ngram",
        "score": 1.0,
    }
    apply_post_dedup_removals(
        out,
        step="answer_overlap",
        reasons=["answer_ngram"],
        train_paths=[train_p],
        rows=[row],
        summary={"against": [str(ag_p)]},
    )
    report = json.loads((out / "contamination_report.json").read_text())
    assert report["totals"]["post_dedup_removed"] == 1
    assert report["totals"]["total_removed"] == 1
    assert report["totals"]["kept"] == 3
    assert report["train_files"][0]["kept"] == 3
    clean = tmp_path / "t12_train.clean.jsonl"
    assert len(clean.read_text().splitlines()) == 3
    assert "t12_train_1" not in clean.read_text()
    summary = json.loads((out / "answer_overlap.json").read_text())
    assert [r["id"] for r in summary["removed"]] == ["t12_train_1"]
    assert "post-dedup steps): 1" in (out / "contamination_report.md").read_text()
    # A second run of the same step is refused, so its rows cannot be lost or doubled.
    with pytest.raises(RuntimeError, match="already ran"):
        apply_post_dedup_removals(
            out,
            step="answer_overlap",
            reasons=["answer_ngram"],
            train_paths=[train_p],
            rows=[],
            summary={},
        )
    # A failing check writes nothing: rows naming an unknown file leave the outputs as they were.
    before = (out / "removed_ids.jsonl").read_text()
    with pytest.raises(ValueError, match="not in train_paths"):
        apply_post_dedup_removals(
            out,
            step="core_overlap",
            reasons=["cve_id"],
            train_paths=[train_p],
            rows=[dict(row, file=str(tmp_path / "other.jsonl"), reason="cve_id")],
            summary={},
        )
    assert (out / "removed_ids.jsonl").read_text() == before
    assert not (out / "core_overlap.json").exists()
    # Rows that repeat an already removed ID are rejected.
    with pytest.raises(ValueError, match="repeat"):
        apply_post_dedup_removals(
            out,
            step="core_overlap",
            reasons=["cve_id"],
            train_paths=[train_p],
            rows=[dict(row, reason="cve_id")],
            summary={},
        )


def test_attack_blocklist_skips_train_exact_rows(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_attack_blocklist",
        Path(__file__).resolve().parents[1] / "scripts" / "make_attack_blocklist.py",
    )
    assert spec and spec.loader
    blocklist = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blocklist)
    rel = "relationship--0a1b2c3d-0000-4000-8000-000000000001"
    rel2 = "relationship--0a1b2c3d-0000-4000-8000-000000000002"
    rows = [
        {"id": f"t12_train_{rel}", "reason": "ngram"},
        {"id": f"t13_dev_{rel2}", "reason": "train_exact"},
        {"id": f"t14_train_{rel2}", "reason": "train_exact_answer"},
        {"id": "t04_train_CVE-2024-0001", "reason": "cve_id"},
    ]
    removed = tmp_path / "removed_ids.jsonl"
    removed.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert blocklist.removed_procedure_keys(removed) == {rel}


def test_verify_manifest_sha256_requires_every_listed_file(tmp_path: Path) -> None:
    import hashlib

    from cybercti.data.dedup import verify_manifest_sha256

    bench = tmp_path / "data" / "processed" / "benchmarks"
    bench.mkdir(parents=True)
    good = bench / "a.jsonl"
    good.write_text('{"x": 1}\n')
    sha = hashlib.sha256(good.read_bytes()).hexdigest()
    manifest = tmp_path / "datasets.yaml"
    manifest.write_text(
        "datasets:\n"
        f"- name: a\n  sha256: {sha}\n  local_path: data/processed/benchmarks/a.jsonl\n"
        f"- name: b\n  sha256: {'0' * 64}\n  local_path: data/processed/benchmarks/b.jsonl\n"
    )
    verify_manifest_sha256([good], manifest, root=tmp_path)
    with pytest.raises(ValueError, match="b.jsonl: listed in"):
        verify_manifest_sha256(
            [good],
            manifest,
            root=tmp_path,
            require_all_under="data/processed/benchmarks/",
        )
