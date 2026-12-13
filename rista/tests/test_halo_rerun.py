"""Tests for cybercti.halo_rerun: the cluster-to-Modal config converter, the dataset link, the cost guard and the
stage chain's resume rules."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import yaml

from cybercti import halo_rerun as hr

REPO = Path(__file__).resolve().parents[1]
MIDTRAIN = REPO / "configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml"
RL_R9 = REPO / "configs/train/halo/stage5_rl_r9.yaml"
MANIFEST = hr.load_manifest(REPO / "data/manifests/datasets.yaml")
REHEARSAL = hr.load_chain(REPO / "configs/modal/chain_rehearsal.yaml")
FINAL = hr.load_chain(REPO / "configs/modal/chain_final.yaml")


def convert(path: Path, paths: list[str], tag: str = "t1") -> tuple[dict, dict, str]:
    text = path.read_text()
    out = hr.convert_config_text(text, prefix_map=hr.prefix_map_for(tag), dataset_paths=paths, header="h1\nh2")
    return yaml.safe_load(text), yaml.safe_load(out), out


def test_midtrain_conversion_changes_paths_only():
    files = hr.resolve_dataset(MANIFEST, "midtrain_v2_g30", REHEARSAL.datasets["midtrain_v2_g30"])
    src, dst, text = convert(MIDTRAIN, [f.volume_path for f in files])
    hr.validate_conversion(src, dst)
    base = "/cache/data/RISys-Lab/CyberCTI-Midtrain/9761d84289e7bf8470e7cfac3bf8ce834954e402/midtrain/v2/g30/"
    assert dst["dataset"] == [base + "train-00000-of-00002.parquet", base + "train-00001-of-00002.parquet"]
    assert dst["model_name_or_path"] == ("/cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/"
                                         "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
    assert dst["chat_template"] == "/opt/cybercti/configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja"
    assert dst["output_dir"] == "/runs/t1/scaleup_midtrain_v2d_g30_full_wb"
    assert dst["assistant_message_template"] == "<|turn>model\n"
    assert text.startswith("# h1\n# h2\n")
    # every non-path line of the source survives verbatim
    keep = [ln for ln in MIDTRAIN.read_text().splitlines()
            if not ln.startswith(("- ", "dataset:", "model_name_or_path:", "chat_template:", "output_dir:"))]
    assert all(ln in text.splitlines() for ln in keep)


def test_rl_config_nested_paths_and_scalar_dataset():
    src, dst, _ = convert(RL_R9, ["/cache/data/RISys-Lab/CyberCTI-SFT/rev/rlvr/v2/data/train.parquet"])
    hr.validate_conversion(src, dst)
    assert dst["dataset"] == ["/cache/data/RISys-Lab/CyberCTI-SFT/rev/rlvr/v2/data/train.parquet"]
    assert dst["rewards"][0]["catalog_dir"] == "/opt/cybercti/catalogs"
    assert dst["rewards"][0]["tokenizer_path"].startswith("/cache/hf/hub/models--google--gemma-4-26B-A4B-it/")
    assert dst["chat_template"] == "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    assert dst["model_name_or_path"] == "/runs/t1/r9_midsft_v2tok25label_ep2_full/checkpoint-894"
    assert dst["rewards"][0]["reward_mode"] == src["rewards"][0]["reward_mode"]


def test_unmapped_cluster_path_is_refused():
    text = "model_name_or_path: $PROJECT_DIR/elsewhere/model\ndataset:\n- $PROJECT_DIR/x.jsonl\noutput_dir: $PROJECT_DIR/hf_home/x\n"
    with pytest.raises(hr.RerunError, match="no container path"):
        hr.convert_config_text(text, prefix_map=hr.prefix_map_for("t"), dataset_paths=["/cache/data/a.parquet"])


def test_catalog_prefix_matches_whole_component_only():
    pm = hr.prefix_map_for("t")
    assert hr.map_path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs", pm) == "/opt/cybercti/catalogs"
    with pytest.raises(hr.RerunError):
        hr.map_path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs_old", pm)


def test_validate_catches_recipe_drift_and_leftover_paths():
    files = hr.resolve_dataset(MANIFEST, "midtrain_v2_g30", REHEARSAL.datasets["midtrain_v2_g30"])
    src, dst, _ = convert(MIDTRAIN, [f.volume_path for f in files])
    with pytest.raises(hr.RerunError, match="non-path keys"):
        hr.validate_conversion(src, {**dst, "learning_rate": 2e-5})
    with pytest.raises(hr.RerunError, match="cluster paths left"):
        hr.validate_conversion(src, {**dst, "output_dir": "$PROJECT_DIR/x"})
    with pytest.raises(hr.RerunError, match="outside"):
        hr.validate_conversion(src, {**dst, "output_dir": "/tmp/x"})


def test_bad_tag_refused():
    with pytest.raises(hr.RerunError):
        hr.prefix_map_for("../x")


def test_dataset_link_and_manifest():
    files = hr.resolve_dataset(MANIFEST, "midtrain_v2_g30", REHEARSAL.datasets["midtrain_v2_g30"])
    assert [f.revision for f in files] == ["9761d84289e7bf8470e7cfac3bf8ce834954e402"] * 2
    assert sum(f.rows for f in files) == 591333
    hr.check_dataset_link(hr.cluster_datasets(yaml.safe_load(MIDTRAIN.read_text())), files)
    with pytest.raises(hr.RerunError, match="do not match"):
        hr.check_dataset_link(["/x/midtrain-00000.jsonl"], files)
    with pytest.raises(hr.RerunError, match="no manifest entry"):
        hr.resolve_dataset(MANIFEST, "nope", {"repo": "RISys-Lab/CyberCTI-SFT", "folder": "sft_stage9/v9/main"})


def test_rehearsal_stage_configs_convert():
    for stage in REHEARSAL.stages:
        ps = hr.prepare_stage_config(REHEARSAL, stage, tag="reh", repo=REPO, manifest=MANIFEST)
        assert ps.out_dir.startswith("/runs/reh/")
        assert all(p.startswith("/cache/data/") for p in ps.cfg["dataset"])
    s1 = hr.prepare_stage_config(REHEARSAL, REHEARSAL.stage("sft_stage1"), tag="reh", repo=REPO, manifest=MANIFEST)
    assert s1.cfg["model_name_or_path"] == "/runs/reh/scaleup_midtrain_v2d_g30_full_wb/checkpoint-LAST"
    # Halo concatenates in list order: main before the CC-BY-SA file, as in the cluster config (not path order)
    assert [p.split("/")[-2] for p in s1.cfg["dataset"]] == ["main", "annoctr_cc_by_sa"]


def test_superseded_final_chain_fails_link_check():
    with pytest.raises(hr.RerunError, match="do not match the Parquet sources"):
        hr.prepare_stage_config(FINAL, FINAL.stage("sft_stage1"), tag="f", repo=REPO, manifest=MANIFEST)


FINAL_A = hr.load_chain(REPO / "configs/modal/chain_final_a.yaml")
FINAL_B = hr.load_chain(REPO / "configs/modal/chain_final_b.yaml")


def test_final_chains_need_no_pending_flag():
    """Since the Dec 10 Hub pushes, every dataset of both final chains has a manifest entry."""
    for chain in (FINAL_A, FINAL_B):
        for s in chain.stages:
            ps = hr.prepare_stage_config(chain, s, tag="f", repo=REPO, manifest=MANIFEST)
            assert ps.files and not any(f.pending for f in ps.files)


V3C_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/sft_stage2/final/cti_traces_v3c-tok25")


@pytest.mark.skipif(not V3C_DIR.is_dir(), reason="v3c cluster data not reachable (cluster only)")
def test_final_chains_stage2_trains_v3c():
    """Stage 2 trains v3c from its Hub configs, matched to the v3c JSONL files the cluster configs name;
    the v3 Hub configs are not used."""
    for chain in (FINAL_A, FINAL_B):
        assert chain.stage("sft_stage2").datasets == ["sft_stage2_v3c", "sft_stage2_v3c_annoctr_cc_by_sa"]
        ps = hr.prepare_stage_config(chain, chain.stage("sft_stage2"), tag="f", repo=REPO, manifest=MANIFEST)
        assert [f.path for f in ps.files] == ["sft_stage2/v3c/data/train-00000-of-00001.parquet",
                                              "sft_stage2/v3c/annoctr_cc_by_sa/train-00000-of-00001.parquet"]
        assert not any(f.pending for f in ps.files)  # cluster list order
        assert [Path(p).name for p in hr.cluster_datasets(ps.cluster_cfg)] == [
            "sft_train.jsonl", "sft_stage2_annoctr_cc_by_sa_v3c.jsonl"]
        assert "cti_traces_v3c-tok25" in ps.cluster_cfg["dataset"][0] and "v3-tok25" not in str(ps.cluster_cfg)
        assert ps.cfg["model_name_or_path"].endswith("_full/checkpoint-LAST")


def test_final_chains_plan():
    for chain, n in ((FINAL_A, 3), (FINAL_B, 4)):
        prepared = [hr.prepare_stage_config(chain, s, tag="f", repo=REPO, manifest=MANIFEST) for s in chain.stages]
        notes = hr.check_chain_graph(prepared)
        assert len(notes) == n and "checkpoint-5077" not in "".join(notes)
        assert not any(f.pending for p in prepared for f in p.files)
        assert prepared[-1].out_dir != prepared[-2].out_dir
    # A and B share the mid-training stage (same output folder under one tag)
    a0 = hr.prepare_stage_config(FINAL_A, FINAL_A.stages[0], tag="f", repo=REPO, manifest=MANIFEST)
    b0 = hr.prepare_stage_config(FINAL_B, FINAL_B.stages[0], tag="f", repo=REPO, manifest=MANIFEST)
    assert a0.text == b0.text.replace("chain final_b", "chain final_a")


def test_recipe_drift_is_refused():
    stage = FINAL_A.stage("sft_stage1")
    cfg = yaml.safe_load((REPO / stage.cluster_config).read_text())
    hr.check_recipe(stage, cfg, REPO)
    cfg["output_dir"] = "/elsewhere"  # a path key may differ
    hr.check_recipe(stage, cfg, REPO)
    cfg["learning_rate"] = 2e-5
    with pytest.raises(hr.RerunError, match="outside path keys: \\['learning_rate'\\]"):
        hr.check_recipe(stage, cfg, REPO)


def _ps(name: str, init: str, out: str, steps: int = 10) -> hr.PreparedStage:
    st = hr.Stage(name=name, cluster_config="x", datasets=[], gpus=4,
                  estimate={"steps_per_epoch": steps, "sec_per_step": 1, "startup_min": 0, "save_min": 0})
    cfg = {"model_name_or_path": init, "output_dir": out, "num_train_epochs": 1}
    return hr.PreparedStage(stage=st, cluster_cfg=cfg, text="", cfg=cfg, files=[], out_dir=out)


def test_chain_graph_rules():
    base = "/cache/hf/model"
    a = _ps("a", base, "/runs/t/a", steps=5077)
    hr.check_chain_graph([a, _ps("b", "/runs/t/a/checkpoint-LAST", "/runs/t/b")])
    with pytest.raises(hr.RerunError, match="not from a checkpoint of the previous"):
        hr.check_chain_graph([a, _ps("b", base, "/runs/t/b")])
    with pytest.raises(hr.RerunError, match="not from a checkpoint of the previous"):
        hr.check_chain_graph([a, _ps("b", "/runs/t/other/checkpoint-LAST", "/runs/t/b")])
    with pytest.raises(hr.RerunError, match="first in the chain"):
        hr.check_chain_graph([_ps("a", "/runs/t/z/checkpoint-LAST", "/runs/t/a")])
    with pytest.raises(hr.RerunError, match="share an output_dir"):
        hr.check_chain_graph([a, _ps("b", "/runs/t/a/checkpoint-LAST", "/runs/t/a")])
    # a named checkpoint must equal the planned steps of the previous stage
    hr.check_chain_graph([a, _ps("b", "/runs/t/a/checkpoint-5077", "/runs/t/b")])
    with pytest.raises(hr.RerunError, match="use checkpoint-LAST"):
        hr.check_chain_graph([_ps("a", base, "/runs/t/a", steps=4990),
                              _ps("b", "/runs/t/a/checkpoint-5077", "/runs/t/b")])


def test_resolve_init_named_checkpoint_against_marker(tmp_path):
    out = str(tmp_path / "a")
    a = _ps("a", "/cache/hf/model", out)
    marker = hr.done_marker(out)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"checkpoint": f"{out}/checkpoint-4990"}))
    assert hr.resolve_init(_ps("b", f"{out}/checkpoint-LAST", "/x"), a) == f"{out}/checkpoint-4990"
    assert hr.resolve_init(_ps("b", f"{out}/checkpoint-4990", "/x"), a) == f"{out}/checkpoint-4990"
    with pytest.raises(hr.RerunError, match="ended at"):
        hr.resolve_init(_ps("b", f"{out}/checkpoint-5077", "/x"), a)


def test_template_copy_matches_cluster_copy():
    cluster = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/"
                   "gemma4-reasoning-effort-thinkoff.jinja")
    if not cluster.is_file():
        pytest.skip("cluster template not reachable")
    assert hr.sha256_file(cluster) == hr.sha256_file(REPO / "configs/train/templates/"
                                                     "gemma4-reasoning-effort-thinkoff.jinja")


# --- cost guard ------------------------------------------------------------------------------------------------------


def test_estimate_midtrain_full_run():
    cfg = yaml.safe_load(MIDTRAIN.read_text())
    e = hr.estimate_stage(cfg, REHEARSAL.stage("midtrain"))
    assert e["steps"] == 5077 and e["saves"] == 6  # save_steps 1000: 1000..5000 plus the final save
    wall = 8 * 60 + 5077 * 2.69 + 6 * 3 * 60
    assert e["wall_s"] == round(wall)
    assert e["gpu_hours"] == pytest.approx(wall / 3600 * 4, abs=1e-3)
    assert e["gpu_usd"] == pytest.approx(wall / 3600 * 4 * 4.99, abs=0.01)
    assert e["usd"] > e["gpu_usd"]
    assert e["guard_s"] == round(1.2 * wall)
    short = hr.estimate_stage(cfg, REHEARSAL.stage("midtrain"), max_steps=10)
    assert short["steps"] == 10 and short["saves"] == 1


def test_epochs_scale_estimate():
    stage = REHEARSAL.stage("sft_stage1")
    one = hr.estimate_stage({"num_train_epochs": 1}, stage)
    two = hr.estimate_stage({"num_train_epochs": 2}, stage)
    assert two["steps"] == 2 * one["steps"]


def test_guard_threshold():
    assert not hr.guard_exceeded(119.9, 100)
    assert hr.guard_exceeded(120.1, 100)


def test_run_guarded_stops_process_group(tmp_path):
    marker = tmp_path / "child_alive"
    # parent shell starts a grandchild; the guard must stop both
    cmd = ["bash", "-c", f"(sleep 30; touch {marker}) & sleep 30"]
    t0 = time.time()
    rc, wall, stopped = hr.run_guarded(cmd, limit_s=1.0, log_path=tmp_path / "log", poll_s=0.2, grace_s=2)
    assert stopped and rc == hr.GUARD_RC and wall < 10 and time.time() - t0 < 10
    time.sleep(0.5)
    assert not marker.exists()


def test_run_guarded_normal_exit_and_total_steps(tmp_path):
    seen = []
    cmd = [sys.executable, "-c", "import time; print('  Total optimization steps = 1,234', flush=True); time.sleep(1)"]
    rc, _, stopped = hr.run_guarded(cmd, limit_s=60, log_path=tmp_path / "log", poll_s=0.2,
                                    on_total_steps=seen.append)
    assert rc == 0 and not stopped and seen == [1234]


# --- chain resume rules ---------------------------------------------------------------------------------------------


@pytest.fixture
def local_layout(tmp_path, monkeypatch):
    """Point the container roots at tmp_path so stage folders can be made."""
    runs = tmp_path / "runs"
    pm = tuple((src, dst.replace(hr.RUNS_ROOT, str(runs))) for src, dst in hr.CLUSTER_PREFIX_MAP)
    monkeypatch.setattr(hr, "CLUSTER_PREFIX_MAP", pm)
    monkeypatch.setattr(hr, "ALLOWED_ROOTS", (*hr.ALLOWED_ROOTS, f"{runs}/"))
    return runs


def _finished_checkpoint(out: Path, step: int) -> None:
    ck = out / f"checkpoint-{step}"
    ck.mkdir(parents=True)
    (ck / "config.json").write_text("{}")
    (ck / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": step}))


def test_final_checkpoint_rules(tmp_path):
    out = tmp_path / "run"
    _finished_checkpoint(out, 1000)
    _finished_checkpoint(out, 5077)
    assert hr.final_checkpoint(out) == (str(out / "checkpoint-5077"), 5077)
    bad = tmp_path / "bad"
    ck = bad / "checkpoint-10"
    ck.mkdir(parents=True)
    (ck / "config.json").write_text("{}")
    (ck / "trainer_state.json").write_text(json.dumps({"global_step": 10, "max_steps": 20}))
    with pytest.raises(hr.RerunError, match="not a finished run"):
        hr.final_checkpoint(bad)


def test_chain_skips_done_and_refuses_partial(local_layout):
    s1 = hr.prepare_stage_config(REHEARSAL, REHEARSAL.stage("midtrain"), tag="r", repo=REPO, manifest=MANIFEST)
    out = Path(s1.out_dir)
    _finished_checkpoint(out, 10)
    marker = hr.done_marker(s1.out_dir)
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"checkpoint": str(out / "checkpoint-10")}))
    res = hr.run_chain(REHEARSAL, tag="r", repo=REPO, stages="midtrain,sft_stage1", dry_run=True)
    assert res[0]["skipped"] and res[1]["dry_run"]
    # Stage 1 resolves checkpoint-LAST to the marker's checkpoint
    s2 = hr.prepare_stage_config(REHEARSAL, REHEARSAL.stage("sft_stage1"), tag="r", repo=REPO, manifest=MANIFEST)
    assert hr.resolve_init(s2, s1) == str(out / "checkpoint-10")
    # a stopped Stage 1 (folder without marker) is refused, not overwritten
    Path(s2.out_dir).mkdir(parents=True)
    with pytest.raises(hr.RerunError, match="without a done marker"):
        hr.run_chain(REHEARSAL, tag="r", repo=REPO, stages="sft_stage1", dry_run=True)
    # --set-aside-stopped renames the stopped folder (never deletes it); the run then goes on to the data check,
    # which fails here because /cache does not exist outside the container
    (Path(s2.out_dir) / "partial.txt").write_text("x")
    with pytest.raises((hr.RerunError, OSError)):
        hr.run_chain(REHEARSAL, tag="r", repo=REPO, stages="sft_stage1", set_aside_stopped=True)
    assert not Path(s2.out_dir).exists()
    aside = list(Path(s2.out_dir).parent.glob(f"{Path(s2.out_dir).name}.stopped-*"))
    assert len(aside) == 1 and (aside[0] / "partial.txt").read_text() == "x"


def test_chain_needs_previous_marker(local_layout):
    with pytest.raises(hr.RerunError, match="needed by a later stage"):
        hr.run_chain(REHEARSAL, tag="r2", repo=REPO, stages="sft_stage1", dry_run=True)
