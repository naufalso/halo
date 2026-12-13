"""Tests for cybercti.halo_from_ckpt: one Halo SFT run on Modal from an uploaded cluster checkpoint and uploaded
cluster JSONL (SFT Stage 2 v5.1 and v5.1n)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from cybercti import halo_from_ckpt as hfc
from cybercti import halo_rerun as hr

REPO = Path(__file__).resolve().parents[1]
SPEC = hfc.load_runs(REPO / hfc.DEFAULT_RUNS_FILE)


def test_v51_configs_convert_paths_only():
    for name, folder in (("v51", "cti_traces_v51"), ("v51nt", "cti_traces_v51nt")):
        pr = hfc.prepare_run(SPEC, name, tag="t1", repo=REPO)
        hr.validate_conversion(pr.src_cfg, pr.cfg)
        base = f"/cache/local/outputs/scaleup/sft_stage2/final/{folder}/"
        assert pr.cfg["dataset"] == [base + "sft_train.jsonl", base + "sft_stage2_cc_by_sa_v5.jsonl"]
        assert pr.init == "/runs/t1/scaleup_sft_stage1_v3_full/checkpoint-LAST"
        assert pr.init_parent == "/runs/t1/scaleup_sft_stage1_v3_full"
        assert pr.out_dir == f"/runs/t1/scaleup_sft_stage2_{name}_ep2_full"
        assert pr.cfg["chat_template"] == "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
        assert pr.cfg["num_train_epochs"] == 2 and pr.cfg["expert_parallel_size"] == 4
        assert pr.cfg["run_name"] == f"scaleup_sft_stage2_{name}_ep2"
        assert [s for _, _, s in pr.data] == [SPEC["runs"][0 if name == "v51" else 1]["data_sha256"][b]
                                              for b in ("sft_train.jsonl", "sft_stage2_cc_by_sa_v5.jsonl")]


def test_out_suffix_changes_output_dir_only():
    pr = hfc.prepare_run(SPEC, "v51", tag="t1", repo=REPO, out_suffix="smoke")
    assert pr.out_dir == "/runs/t1/scaleup_sft_stage2_v51_ep2_full-smoke"
    hr.validate_conversion(pr.src_cfg, pr.cfg)
    with pytest.raises(hr.RerunError, match="bad out_suffix"):
        hfc.prepare_run(SPEC, "v51", tag="t1", repo=REPO, out_suffix="../x")


def test_runs_file_must_cover_the_trained_files_exactly():
    spec = copy.deepcopy(SPEC)
    del spec["runs"][0]["data_sha256"]["sft_stage2_cc_by_sa_v5.jsonl"]
    with pytest.raises(hr.RerunError, match="no sha256"):
        hfc.prepare_run(spec, "v51", tag="t1", repo=REPO)
    spec = copy.deepcopy(SPEC)
    spec["runs"][0]["data_sha256"]["extra.jsonl"] = "0" * 64
    with pytest.raises(hr.RerunError, match="does not train"):
        hfc.prepare_run(spec, "v51", tag="t1", repo=REPO)
    with pytest.raises(hr.RerunError, match="no run"):
        hfc.prepare_run(SPEC, "v6", tag="t1", repo=REPO)


def test_data_outside_outputs_refused():
    with pytest.raises(hr.RerunError, match="only files under"):
        hfc.data_volume_path("$PROJECT_DIR/hf_home/x.jsonl")


def test_estimate_overestimates_v5_steps():
    pr = hfc.prepare_run(SPEC, "v51", tag="t1", repo=REPO)
    e = hfc.estimate(pr)
    assert e["steps"] == 4800 and e["saves"] == 1 and e["gpus"] == 4
    assert 3.6 < e["wall_s"] / 3600 < 3.8
    assert e["guard_s"] == round(e["wall_s"] * hr.GUARD_FACTOR)
    assert hfc.estimate(pr, 2)["steps"] == 2


def _init_spec(ck: Path) -> dict:
    files = [p for p in ck.iterdir() if p.is_file()]
    return {"cluster_dir": str(ck), "step": 7, "files": len(files), "bytes": sum(p.stat().st_size for p in files),
            "sha256": {n: hr.sha256_file(ck / n) for n in ("config.json", "trainer_state.json")}}


def _fake_ckpt(parent: Path, step: int = 7) -> Path:
    ck = parent / f"checkpoint-{step}"
    ck.mkdir(parents=True)
    (ck / "config.json").write_text("{}")
    (ck / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": step}))
    (ck / "model-00001-of-00001.safetensors").write_bytes(b"x" * 100)
    return ck


def test_check_init(tmp_path):
    ck = _fake_ckpt(tmp_path / "init")
    spec = _init_spec(ck)
    assert hfc.check_init(tmp_path / "init", spec) == str(ck)
    (ck / "model-00001-of-00001.safetensors").write_bytes(b"x" * 99)  # a short upload
    with pytest.raises(hr.RerunError, match="incomplete upload"):
        hfc.check_init(tmp_path / "init", spec)
    (ck / "model-00001-of-00001.safetensors").write_bytes(b"x" * 100)
    with pytest.raises(hr.RerunError, match="step 7"):
        hfc.check_init(tmp_path / "init", {**spec, "step": 8})
    with pytest.raises(hr.RerunError, match="sha256"):
        hfc.check_init(tmp_path / "init", {**spec, "sha256": {"config.json": "0" * 64}})


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """Container roots under tmp_path; a fake init checkpoint and data files that match a copy of the runs file."""
    runs, data = tmp_path / "runs", tmp_path / "cache_local/"
    pm = tuple((src, dst.replace(hr.RUNS_ROOT, str(runs))) for src, dst in hr.CLUSTER_PREFIX_MAP)
    monkeypatch.setattr(hr, "CLUSTER_PREFIX_MAP", pm)
    monkeypatch.setattr(hr, "RUNS_ROOT", str(runs))
    monkeypatch.setattr(hr, "ALLOWED_ROOTS", (*hr.ALLOWED_ROOTS, f"{runs}/", f"{data}/"))
    monkeypatch.setattr(hfc, "LOCAL_DATA_ROOT", f"{data}/")
    spec = copy.deepcopy(SPEC)
    ck = _fake_ckpt(runs / "tg/scaleup_sft_stage1_v3_full", step=2644)
    spec["init"] = {**_init_spec(ck), "step": 2644}
    for r in spec["runs"]:
        src = yaml.safe_load((REPO / r["cluster_config"]).read_text())
        for p in hr.cluster_datasets(src):
            vol = Path(hfc.data_volume_path(p))
            vol.parent.mkdir(parents=True, exist_ok=True)
            vol.write_text(f"{r['name']} {vol.name}\n")
            r["data_sha256"][vol.name] = hr.sha256_file(vol)
    return spec, runs


def test_run_dry_run_skip_and_stopped_rules(layout):
    spec, runs = layout
    res = hfc.run_from_ckpt(spec, "v51", tag="tg", repo=REPO, dry_run=True)
    assert res["dry_run"] and res["init"] == str(runs / "tg/scaleup_sft_stage1_v3_full/checkpoint-2644")
    out = runs / "tg/scaleup_sft_stage2_v51_ep2_full"
    # a stopped run (folder without a done marker) is refused, then set aside by rename, never deleted
    (out).mkdir(parents=True)
    (out / "partial.txt").write_text("x")
    with pytest.raises(hr.RerunError, match="stopped run"):
        hfc.run_from_ckpt(spec, "v51", tag="tg", repo=REPO, dry_run=True)
    with pytest.raises(hr.RerunError, match="sha256"):  # set aside, then the corrupted data file stops it
        bad = copy.deepcopy(spec)
        bad["runs"][0]["data_sha256"]["sft_train.jsonl"] = "0" * 64
        hfc.run_from_ckpt(bad, "v51", tag="tg", repo=REPO, set_aside_stopped=True)
    aside = list(out.parent.glob(f"{out.name}.stopped-*"))
    assert len(aside) == 1 and (aside[0] / "partial.txt").read_text() == "x" and not out.exists()
    # a finished run is skipped by its done marker
    marker = hr.done_marker(str(out))
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"checkpoint": str(out / "checkpoint-4380")}))
    assert hfc.run_from_ckpt(spec, "v51", tag="tg", repo=REPO)["skipped"]


def test_run_refuses_a_wrong_init(layout):
    spec, _runs = layout
    bad = copy.deepcopy(spec)
    bad["init"]["bytes"] += 1
    with pytest.raises(hr.RerunError, match="incomplete upload"):
        hfc.run_from_ckpt(bad, "v51nt", tag="tg", repo=REPO, dry_run=True)
    with pytest.raises(hr.RerunError, match="no checkpoint-N"):  # nothing uploaded under another tag
        hfc.run_from_ckpt(spec, "v51nt", tag="other", repo=REPO, dry_run=True)


def test_runs_file_agrees_with_cluster_sha256sums():
    for r in SPEC["runs"]:
        if not Path(r["sha256sums"]).is_file():
            pytest.skip("cluster data not here")
        hfc.check_sums_file(SPEC, r["name"])
