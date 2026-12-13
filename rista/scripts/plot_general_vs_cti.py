"""General skills against CTI: scatter plots for our models and the open models we compared.

Reads saved predictions only (no model or API calls) and re-scores them with the strict scorer
values stored in the rows and with the lenient fallback of scripts/stage5_lenient_rescore.py
(--reasoning level, reply keys from both sections of configs/tasks.yaml; the same rules for every
model). Three figures, PNG (300 dpi) and SVG, plus the CSV of every plotted value:

1. fig1_selection_{strict,lenient}: every model on the selection sample (compare_set_v1: up to 300
   items of each of the 20 public benchmarks, 100 per general benchmark, 4,118 items), one reply
   per item (seed 42). Open models ran on exactly these items; our models and the other full-set
   runs (DART-CTI on Gemma, Qwen4) are restricted from their full-set seed-42 predictions to the
   same item ids. Left panel: all models; right panel: the zoomed top-right region.
2. fig2_ours_fullset_{strict,lenient}: our models only, every item of the full sets, all sampling
   seeds present (42, plus 43 and 44 from the <run>_s4344 folder); item scores are averaged over
   seeds before the means, as in scripts/stage5_final_full.py.
3. fig3_benchv2_vs_general: y = CTI-19 mean from outputs/coordinator/cti19/cti19_seeds.csv when that file
   exists; otherwise the old benchmark v2 task mean (equal-weight mean of the task_mean group of
   each task in the latest score folder of outputs/benchmark_scaleup/phase2/reeval/scores/<build>/,
   CAPEC family not included), and the title, axis and footer then say so. x = the strict general mean
   of figure 1, models present in both.

Axes: x = general mean (IFEval, MMLU-Pro, MATH-500, BFCL, refusal set; equal weight), y = CTI mean
over the 15 CTI benchmarks, equal weight (the "CTI overall mean (15 benchmarks, equal weight)" of
scripts/stage5_final_full.py). Error bars: 2 SE over items, combined over benchmarks as
sqrt(sum se_b^2) / k. Figure 3's y bars are approximate: each task's 95% bootstrap interval (cluster
bootstrap where the benchmark uses one) is turned into an SE by width / 3.92 and combined the same way.

Two stages because the main .venv has no matplotlib:
  compute  (main .venv, needs src/cybercti): writes the CSVs; per-run item scores are cached under
           <out>/cache and reused while the prediction files are unchanged.
  plot     (any Python with matplotlib; default PLOT_PYTHON =
           $PROJECT_DIR/workspace/CamouflageAnything/.venv/bin/python): reads the CSV, draws.
  all      compute, then runs `plot` with PLOT_PYTHON.

Regenerate everything (also after the RL pick lands; runs whose final predictions do not exist yet
are skipped with a note, and the pipeline arrows join the stages that exist), one command:
  srun -p prod -A "$SLURM_ACCOUNT" -c 4 --mem 32G -t 60 bash -c 'cd $PROJECT_DIR/workspace/CyberCTI && \
    PYTHONPATH=$PWD/src CYBERCTI_TASKS_CONFIG=$PWD/configs/tasks.yaml \
    .venv/bin/python scripts/plot_general_vs_cti.py all'
To change the RL pick, edit the "rl_pick" row of OURS (run folder and label). Never run on the
login node.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
OPEN = Path("$PROJECT_DIR/workspace/CyberCTI-s5-eval/outputs/stage5/open_models")
QWEN4 = REPO / "outputs/coordinator/qwen4_eval/runs/qwen4_35b_fp8_final"
BENCH_ROOT = REPO / "outputs/benchmark_scaleup/phase2/reeval/scores"
BENCH_BUILD = "rv_v2p_20261212a"
OUT = REPO / "outputs/coordinator/plots"
PLOT_PYTHON = os.environ.get("PLOT_PYTHON", "$PROJECT_DIR/workspace/CamouflageAnything/.venv/bin/python")

# Same benchmark lists as scripts/stage5_final_full.py and scripts/stage5_lenient_rescore.py.
GENERAL = ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")
CTI15 = ("athenabench_ckt", "athenabench_rcm", "athenabench_vsp", "athenabench_ate", "athenabench_rms",
         "athenabench_taa", "cybermetric_500", "aptner_ner", "annoctr_ner", "azerg_ner", "ctibench_mcq",
         "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa")
BENCHES = CTI15 + GENERAL

# Groups: legend label, colour (Okabe-Ito, colour-blind safe), marker (second encoding).
GROUPS = {
    "pipeline": ("Ours: pipeline stages", "#0072B2", "o"),
    "alt": ("Ours: alternatives and ablations", "#56B4E9", "D"),
    "open_general": ("Open general models", "#E69F00", "s"),
    "open_cti": ("Open CTI-specialised models", "#009E73", "^"),
    "frontier": ("Frontier model (our teacher)", "#CC79A7", "*"),
}

# Our full-set runs (folder under EVAL; seeds 43 and 44 in <run>_s4344 when present).
# stage: position on the pipeline arrows (None: not on the pipeline). bench: model name in the
# benchmark v2 score folder. plot: False keeps a row in the CSV only.
OURS = [
    dict(key="gemma_base", label="Gemma base", group="pipeline", run="final_base", stage=0, bench="gemma_base"),
    dict(key="mt_v2", label="MT-v2", group="pipeline", run="final_su_midtrain_1ep", stage=1, bench="su_midtrain_1ep"),
    dict(key="sft_s1", label="MT-v2 + SFT Stage 1", group="pipeline", run="su_s1v3_final", stage=2, bench="su_s1v3"),
    dict(key="v5", label="v5: MT-v2 + SFT-v5", group="pipeline", run="su_v5_ep2_final", stage=3, bench="su_v5_ep2"),
    dict(key="rl_pick", label="RISTA: v5 + RL GRPO step 200", group="pipeline",
         run="su_v5_rl_ck200_final", stage=4, bench="su_v5_rl_ck200"),
    dict(key="r9", label="RISTA-PoC: MT-v1 + SFT-v2", group="alt", run="final_r9", bench="r9"),
    dict(key="v51", label="v5.1: MT-v2 + SFT-v5.1", group="alt", run="su_v51_ep2_final", bench="su_v51_ep2"),
    dict(key="v51nt", label="v5.1 + NER", group="alt", run="su_v51nt_ep2_final", bench="su_v51nt_ep2"),
    dict(key="rl_v3", label="RL v3: MT-v2 + SFT-v3 (S2 2 ep) + RL", group="alt", run="su_v3a_ep2_rl_final",
         bench="su_v3a_ep2_rl"),
    dict(key="sdpg", label="v5 + SDPG step 150 (ablation)", group="alt", run="su_v5_sdpg_ck150_final",
         bench="su_v5_sdpg_ck150"),
    dict(key="grpo100", label="v5 + RL GRPO step 100", group="alt", run="su_v5_rl_ck100_final", bench="su_v5_rl_ck100",
         plot=False),
    dict(key="grpo150", label="v5 + RL GRPO step 150", group="alt", run="su_v5_rl_ck150_final", bench="su_v5_rl_ck150",
         plot=False),
    # Older arms: CSV only.
    dict(key="mt_v1", label="MT-v1", group="alt", run="final_r3_midtrain", bench="r3_midtrain", plot=False),
    dict(key="r9_rl60", label="MT-v1 + SFT-v2 + RL (60 steps)", group="alt", run="final_rl_ck60", bench="rl_ck60",
         plot=False),
    dict(key="mt_v2_2ep", label="MT-v2 (2 ep)", group="alt", run="final_su_midtrain_2ep", bench="su_midtrain_2ep",
         plot=False),
    dict(key="v3a", label="MT-v2 + SFT-v3", group="alt", run="su_v3a_final", bench="su_v3a", plot=False),
    dict(key="v3b", label="MT-v2 + K + SFT-v3", group="alt", run="su_v3b_final", bench="su_v3b", plot=False),
    dict(key="v3a_ep2", label="MT-v2 + SFT-v3 (S2 2 ep)", group="alt", run="su_v3a_ep2_final", bench="su_v3a_ep2",
         plot=False),
    dict(key="v5nsm", label="MT-v2 + SFT-v5 (no short mitigation rows)", group="alt", run="su_v5nsm_ep2_final",
         bench="su_v5nsm_ep2", plot=False),
]

# Other full-set runs, plotted only on the selection sample (restricted to its item ids).
FULLSET_OTHERS = [
    dict(key="dart", label="Gemma + DART-CTI SFT", group="open_cti", path=EVAL / "final_r2_dart",
         route="local, bf16 (our SFT of Gemma on the released DART-CTI data)", bench=None),
    dict(key="qwen4", label="Qwen4-35B-A3B (FP8)", group="open_general", path=QWEN4,
         route="local, FP8 release, vLLM", bench=None),
]

# Open-model runs on the selection sample (folder under OPEN/runs, parts t1, cti, general).
OPEN_RUNS = [
    dict(key="qwen35_9b", label="Qwen3.5-9B", group="open_general", run="cmp1_qwen35_9b", bench="qwen35_9b"),
    dict(key="nemo_light", label="Nemotron-3.5-Lightning-30B-A3B", group="open_general",
         run="cmp1_nemotron35_lightning", bench="nemotron35_lightning"),
    dict(key="muse", label="Muse-Glimmer-30B", group="open_general", run="cmp1_muse_glimmer30b",
         bench="muse_glimmer30b"),
    dict(key="qwen38_27b", label="Qwen3.8-27B", group="open_general", run="cmp1_qwen38_27b", bench="qwen38_27b"),
    dict(key="gptoss", label="gpt-oss-120b", group="open_general", run="cmp1_gptoss120b", bench="gptoss120b"),
    dict(key="nemo_super", label="Nemotron-3.5-Super-VL-120B-A12B", group="open_general",
         run="cmp1_nemotron35super", bench="nemotron35super"),
    dict(key="glm", label="GLM-5.3-Flash", group="open_general", run="cmp1_glm53flash", bench="glm53flash"),
    dict(key="qwen3_8b_off", label="Qwen3-8B (thinking off)", group="open_general", run="pairs_qwen3_8b_nothink",
         bench="qwen3_8b_nothink"),
    dict(key="qwen3_8b_on", label="Qwen3-8B (thinking on)", group="open_general", run="pairs_qwen3_8b_think",
         bench="qwen3_8b_think"),
    dict(key="llama31", label="Llama-3.1-8B-Instruct", group="open_general", run="pairs_llama31_8b",
         bench="llama31_8b"),
    dict(key="dsv41", label="DeepSeek-V4.1-Flash (teacher)", group="frontier", run="cmp1_dsv41flash",
         bench="dsv41flash"),
    dict(key="redsage", label="RedSage-Qwen3-8B-Ins", group="open_cti", run="cmp1_redsage8b", bench="redsage8b"),
    dict(key="fs8b", label="Foundation-Sec-8B-Instruct", group="open_cti", run="cmp1_foundationsec8b",
         bench="foundationsec8b"),
    dict(key="fs11", label="Foundation-Sec-1.1-8B-Instruct", group="open_cti", run="pairs_foundationsec11",
         bench="foundationsec11"),
    dict(key="fs8b_r", label="Foundation-Sec-8B-Reasoning", group="open_cti", run="pairs_foundationsec8b_reasoning",
         bench="foundationsec8b_reasoning"),
    dict(key="primus_m", label="Llama-Primus-Merged", group="open_cti", run="pairs_primus_merged",
         bench="primus_merged"),
    dict(key="primus_r", label="Llama-Primus-Reasoning", group="open_cti", run="pairs_primus_reasoning",
         bench="primus_reasoning"),
    dict(key="mist8b", label="MiST-8B", group="open_cti", run="cmp1_mist8b", bench="mist8b"),
    dict(key="mist30b", label="MiST-30B-A3B", group="open_cti", run="cmp1_mist30b3", bench="mist30b"),
]
PARTS = ("t1", "cti", "general")

FIELDS = ["figure", "key", "label", "group", "plotted", "item_set", "seeds", "n_general", "n_cti",
          "general_strict", "general_strict_2se", "cti_strict", "cti_strict_2se",
          "general_lenient", "general_lenient_2se", "cti_lenient", "cti_lenient_2se",
          "benchv2_task_mean", "benchv2_2se", "benchv2_tasks", "route", "source"]


# ---------------------------------------------------------------------------------------- compute

def _sig(files: list[Path]) -> list[list]:
    return [[str(f), f.stat().st_size, int(f.stat().st_mtime)] for f in files]


def item_scores(key: str, files: list[Path], items_dirs: list[Path], lr, ctx) -> dict:
    """{bench: {"strict": {id: s}, "lenient": {id: s}}} for one run; seeds averaged per item.
    Cached in OUT/cache/<key>.json while the prediction files are unchanged."""
    cache = OUT / "cache" / f"{key}.json"
    sig = _sig(files)
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("sig") == sig:
            return c["scores"]
    items: dict = {}
    for d in items_dirs:
        if d.exists():
            items = {**lr.item_map(d), **items}
    res = lr.rescore_part(files, items, ctx["cat"], ctx["keys"], reasoning=True)
    scores = {b: {"strict": e["item_strict"], "lenient": e["item_lenient_reasoning"]} for b, e in res.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"sig": sig, "scores": scores}))
    return scores


def agg(scores: dict, benches: tuple[str, ...], field: str, keep: dict[str, set[str]] | None):
    """Equal-weight mean over benches, 2 SE = 2 sqrt(sum se_b^2) / k; None when a bench is missing."""
    means, ses, n = [], [], 0
    for b in benches:
        d = scores.get(b, {}).get(field, {})
        if keep is not None:
            d = {i: v for i, v in d.items() if i in keep[b]}
        if len(d) < 2:
            return None, None, 0
        v = list(d.values())
        means.append(sum(v) / len(v))
        ses.append(statistics.stdev(v) / math.sqrt(len(v)))
        n += len(v)
    k = len(benches)
    return 100 * sum(means) / k, 200 * math.sqrt(sum(s * s for s in ses)) / k, n


def our_seed_files(run: str, all_seeds: bool) -> tuple[list[Path], list[Path], list[int]]:
    dirs = [EVAL / run] + ([EVAL / f"{run}_s4344"] if all_seeds else [])
    files, idirs, seeds = [], [], []
    for d in dirs:
        for f in sorted((d / "final").glob("predictions_seed*.jsonl")):
            s = int(f.name.removeprefix("predictions_seed").removesuffix(".jsonl"))
            if not all_seeds and s != 42:
                continue
            files.append(f)
            seeds.append(s)
            idirs.append(d / "inputs")
    return files, idirs, seeds


def selection_ids() -> dict[str, set[str]]:
    keep: dict[str, set[str]] = {b: set() for b in BENCHES}
    ref = OPEN / "runs" / "cmp1_dsv41flash"
    for part in PARTS:
        with (ref / part / "predictions_seed42.jsonl").open(encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    r = json.loads(ln)
                    keep.setdefault(str(r["task"]), set()).add(str(r["id"]))
    return keep


CTI19_CSV = REPO / "outputs/coordinator/cti19/cti19_seeds.csv"


def bench_v2() -> tuple[dict[str, tuple[float, float, int]], str]:
    """CTI-19 mean per model (19 tasks, equal weight, seeds averaged where present) from
    scripts/cti19_table.py's cti19_seeds.csv; falls back to the old 6-task benchmark v2 mean."""
    if CTI19_CSV.exists():
        import csv
        out = {}
        with CTI19_CSV.open() as fh:
            lines = []
            for line in fh:  # the model table ends at the first blank line (paired rows follow)
                if not line.strip():
                    break
                lines.append(line)
            for r in csv.DictReader(lines):
                if r.get("cti19"):
                    se2 = float(r["cti19_2se"]) if r.get("cti19_2se") else 0.0
                    out[r["model"]] = (float(r["cti19"]), se2, 19)
        return out, f"{CTI19_CSV} (CTI-19, seeds as listed there; 2 SE 0 where one seed)"
    folders = sorted(p for p in (BENCH_ROOT / BENCH_BUILD).iterdir() if (p / "results.json").exists())
    src = folders[-1]
    res = json.loads((src / "results.json").read_text())["results"]
    out = {}
    tasks_all = sorted({t for m in res.values() for t in m})
    for m, per in res.items():
        vals = [per[t]["task_mean"] for t in tasks_all if t in per and "task_mean" in per[t]]
        if len(vals) != len(tasks_all):
            print(f"note: benchmark v2: {m} has {len(vals)} of {len(tasks_all)} task means; left out")
            continue
        k = len(vals)
        mean = sum(v["mean"] for v in vals) / k
        se = math.sqrt(sum(((v["hi"] - v["lo"]) / 3.92) ** 2 for v in vals)) / k
        out[m] = (100 * mean, 200 * se, k)
    return out, f"{src} (tasks {', '.join(tasks_all)})"


def compute(a: argparse.Namespace) -> None:
    import importlib.util

    import yaml
    spec = importlib.util.spec_from_file_location("lr", REPO / "scripts/stage5_lenient_rescore.py")
    lr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lr)
    from cybercti.catalogs import CatalogBundle
    tasks = yaml.safe_load((REPO / "configs/tasks.yaml").read_text())
    ctx = {"cat": CatalogBundle.load_default(str(REPO / "data/raw/catalogs")),
           "keys": lr.reply_keys(tasks, benchmarks=True)}
    OUT.mkdir(parents=True, exist_ok=True)
    keep = selection_ids()
    print("selection sample:", sum(len(v) for v in keep.values()), "items;",
          ", ".join(f"{b} {len(keep[b])}" for b in BENCHES))
    registry = {}
    for f in (OPEN / "models.json",):
        for m in json.loads(f.read_text()):
            registry[Path(m["run"]).name] = m
    bv2, bv2_src = bench_v2()
    print("benchmark v2 source:", bv2_src)
    rows, per_bench = [], []

    def add(fig: str, m: dict, scores: dict, seeds: list[int], keep_ids, route: str, source: str,
            item_set: str) -> None:
        g = [agg(scores, GENERAL, f, keep_ids) for f in ("strict", "lenient")]
        c = [agg(scores, CTI15, f, keep_ids) for f in ("strict", "lenient")]
        if g[0][0] is None or c[0][0] is None:
            missing = [b for b in BENCHES if b not in scores]
            print(f"note: {fig} {m['label']}: benchmarks missing {missing}; dropped")
            return
        row = dict(figure=fig, key=m["key"], label=m["label"], group=m["group"],
                   plotted=int(m.get("plot", True)), item_set=item_set, seeds="+".join(map(str, seeds)),
                   n_general=g[0][2], n_cti=c[0][2],
                   general_strict=g[0][0], general_strict_2se=g[0][1], cti_strict=c[0][0], cti_strict_2se=c[0][1],
                   general_lenient=g[1][0], general_lenient_2se=g[1][1], cti_lenient=c[1][0],
                   cti_lenient_2se=c[1][1], route=route, source=source)
        if fig == "fig1" and m.get("bench") and m["bench"] in bv2:
            row["benchv2_task_mean"], row["benchv2_2se"], row["benchv2_tasks"] = bv2[m["bench"]]
        rows.append(row)
        for b in BENCHES:
            for f in ("strict", "lenient"):
                d = scores.get(b, {}).get(f, {})
                if keep_ids is not None:
                    d = {i: v for i, v in d.items() if i in keep_ids[b]}
                if d:
                    per_bench.append(dict(figure=fig, key=m["key"], bench=b, field=f, n=len(d),
                                          mean=100 * sum(d.values()) / len(d)))

    def check_cover(label: str, scores: dict, exact: bool) -> None:
        for b in BENCHES:
            have = set(scores.get(b, {}).get("strict", {}))
            miss = keep[b] - have
            extra = have - keep[b]
            if miss or (exact and extra):
                print(f"WARNING: {label}: {b}: {len(miss)} selection items missing"
                      + (f", {len(extra)} extra" if exact else ""))

    sel = "selection sample (compare_set_v1), seed 42"
    for m in OURS:
        files, idirs, seeds = our_seed_files(m["run"], all_seeds=False)
        if not files:
            print(f"note: {m['label']}: no finished final/predictions_seed42.jsonl in {EVAL / m['run']}; skipped")
            continue
        sc = item_scores(f"{m['key']}_s42", files, idirs, lr, ctx)
        check_cover(m["label"], sc, exact=False)
        add("fig1", m, sc, seeds, keep, "local, bf16", str(EVAL / m["run"]), sel)
        files, idirs, seeds = our_seed_files(m["run"], all_seeds=True)
        if len(seeds) > 1:
            sc = item_scores(f"{m['key']}_all", files, idirs, lr, ctx)
        add("fig2", m, sc, seeds, None, "local, bf16",
            " + ".join(sorted({str(f.parent.parent) for f in files})), "full public sets")
    for m in FULLSET_OTHERS:
        files = sorted((m["path"] / "final").glob("predictions_seed42.jsonl"))
        if not files:
            print(f"note: {m['label']}: no predictions in {m['path']}; skipped")
            continue
        sc = item_scores(f"{m['key']}_s42", files, [m["path"] / "inputs"], lr, ctx)
        check_cover(m["label"], sc, exact=False)
        add("fig1", m, sc, [42], keep, m["route"], str(m["path"]), sel)
    for m in OPEN_RUNS:
        run = OPEN / "runs" / m["run"]
        files = [run / p / "predictions_seed42.jsonl" for p in PARTS]
        if not all(f.exists() for f in files):
            print(f"note: {m['label']}: missing parts in {run}; skipped")
            continue
        sc = item_scores(f"open_{m['key']}", files, [run / "inputs"], lr, ctx)
        check_cover(m["label"], sc, exact=True)
        reg = registry.get(m["run"], {})
        add("fig1", m, sc, [42], keep, reg.get("route", ""), str(run), sel)
    with (OUT / "general_vs_cti_values.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})
    with (OUT / "general_vs_cti_per_benchmark.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["figure", "key", "bench", "field", "n", "mean"])
        w.writeheader()
        for r in per_bench:
            w.writerow({**r, "mean": f"{r['mean']:.2f}"})
    (OUT / "benchv2_source.txt").write_text(bv2_src + "\n")
    print(f"wrote {len(rows)} rows to {OUT / 'general_vs_cti_values.csv'}")
    for r in rows:
        print(f"{r['figure']} | {r['label']} | seeds {r['seeds']} | general {r['general_strict']:.1f} "
              f"({r['general_strict_2se']:.1f}) / {r['general_lenient']:.1f} | CTI {r['cti_strict']:.1f} "
              f"({r['cti_strict_2se']:.1f}) / {r['cti_lenient']:.1f}"
              + (f" | bench v2 {r['benchv2_task_mean']:.1f}" if r.get("benchv2_task_mean") is not None else ""))


# ------------------------------------------------------------------------------------------- plot

def read_rows() -> list[dict]:
    with (OUT / "general_vs_cti_values.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in FIELDS:
            if k.startswith(("general_", "cti_", "benchv2_")) and k != "benchv2_tasks":
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def place_labels(ax, pts: list[tuple[float, float, str]], fontsize: float = 6.5, avoid: list | None = None) -> None:
    """Greedy direct labels: for each point try offsets around it and keep the first that overlaps
    no placed label, no marker and stays inside the axes; long offsets get a thin leader line."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    trans = ax.transData
    axbox = ax.get_window_extent(r)
    disp = [trans.transform((x, y)) for x, y, _ in pts]
    marker_boxes = [(dx - 5, dy - 5, dx + 5, dy + 5) for dx, dy in disp]
    placed: list[tuple[float, float, float, float]] = []
    for art in avoid or []:  # legends or patches the labels must not cover
        e = art.get_window_extent(r)
        placed.append((e.x0, e.y0, e.x1, e.y1))
    dpi_scale = fig.dpi / 72.0

    def overlaps(b, others):
        return sum(max(0, min(b[2], o[2]) - max(b[0], o[0])) * max(0, min(b[3], o[3]) - max(b[1], o[1]))
                   for o in others)

    order = sorted(range(len(pts)), key=lambda i: -disp[i][1])
    cands = []
    for rad in (6, 13, 22, 34, 50):
        for ang in (0, 180, 90, 270, 45, 135, 315, 225, 20, 160, 340, 200):
            cands.append((rad * math.cos(math.radians(ang)), rad * math.sin(math.radians(ang)), rad))
    for i in order:
        x, y, text = pts[i]
        dx, dy = disp[i]
        t = ax.text(x, y, text, fontsize=fontsize, color="#222222", zorder=6)
        bb = t.get_window_extent(r)
        w, h = bb.width, bb.height
        best, best_cost = None, None
        for ox, oy, rad in cands:
            ox, oy = ox * dpi_scale, oy * dpi_scale
            ha_left = ox >= -1e-6
            x0 = dx + ox + (2 if ha_left else -w - 2) if abs(ox) > 1e-6 else dx - w / 2
            y0 = dy + oy - h / 2 if abs(oy) < 1e-6 else (dy + oy if oy > 0 else dy + oy - h)
            b = (x0, y0, x0 + w, y0 + h)
            out = (max(0, axbox.x0 - b[0]) + max(0, b[2] - axbox.x1) + max(0, axbox.y0 - b[1])
                   + max(0, b[3] - axbox.y1)) * h * 10
            own = [mb for j, mb in enumerate(marker_boxes) if j != i]
            cost = overlaps(b, placed) * 4 + overlaps(b, own) + out + rad * 0.5
            if best_cost is None or cost < best_cost:
                best, best_cost = (b, rad), cost
            if cost <= rad * 0.5 + 1e-9:
                break
        b, rad = best
        tx, ty = trans.inverted().transform((b[0], b[1]))
        t.set_position((tx, ty))
        t.set_ha("left")
        t.set_va("bottom")
        placed.append(b)
        if rad >= 13:
            cx = min(max(dx, b[0]), b[2])
            cy = min(max(dy, b[1]), b[3])
            lx, ly = trans.inverted().transform((cx, cy))
            ax.plot([x, lx], [y, ly], color="#555555", lw=0.6, zorder=5)


def draw_points(ax, rows: list[dict], gx: str, gy: str, ex: str | None, ey: str | None, label_fn) -> list:
    pts = []
    for r in rows:
        name, color, marker = GROUPS[r["group"]]
        x, y = r[gx], r[gy]
        if x is None or y is None:
            continue
        hollow = r["key"] in ("sdpg", "rl_pick")
        ax.errorbar(x, y, xerr=r[ex] if ex else None, yerr=r[ey] if ey else None, fmt="none",
                    ecolor=color, elinewidth=0.8, alpha=0.4, capsize=0, zorder=2)
        size = 90 if marker == "*" else 34
        ax.scatter([x], [y], s=size, marker=marker, facecolor="white" if hollow else color,
                   edgecolor=color if hollow else "white", linewidth=1.3 if hollow else 0.6, zorder=4)
        pts.append((x, y, label_fn(r)))
    return pts


def draw_pipeline(ax, rows: list[dict], gx: str, gy: str) -> None:
    from matplotlib.patches import FancyArrowPatch
    stage = {o["key"]: o["stage"] for o in OURS if o.get("stage") is not None}
    nodes = sorted((stage[r["key"]], r) for r in rows if r["key"] in stage and r[gx] is not None)
    for (s0, a), (s1, b) in zip(nodes, nodes[1:]):
        prov = b["key"] == "rl_pick"
        ax.add_patch(FancyArrowPatch((a[gx], a[gy]), (b[gx], b[gy]), arrowstyle="-|>", mutation_scale=9,
                                     color=GROUPS["pipeline"][1], lw=1.1, alpha=0.9, zorder=3,
                                     linestyle=(0, (3, 2)) if prov else "-", shrinkA=5, shrinkB=6,
                                     connectionstyle="arc3,rad=0.06"))


def legend(ax, groups: list[str], extra: list | None = None, loc: str = "lower right"):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], ls="none", marker=GROUPS[g][2], color=GROUPS[g][1], markeredgecolor="white",
                 markersize=9 if GROUPS[g][2] == "*" else 6, label=GROUPS[g][0]) for g in groups]
    hs += extra or []
    return ax.legend(handles=hs, loc=loc, fontsize=7, frameon=True, framealpha=0.9, edgecolor="#cccccc")


def style(ax) -> None:
    ax.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(labelsize=7, colors="#444444")


XLAB = "General mean, % (IFEval, MMLU-Pro, MATH-500, BFCL, refusal; equal weight)"
YLAB = "CTI mean, % (15 CTI benchmarks, equal weight)"


def pipeline_handles(rs: list[dict]):
    """Legend entries for the arrows and hollow markers, only for what the figure draws."""
    from matplotlib.lines import Line2D
    c = GROUPS["pipeline"][1]
    keys = {r["key"] for r in rs}
    hs = [Line2D([], [], color=c, lw=1.1, label="Pipeline order (arrow)")]
    if "rl_pick" in keys:
        hs.append(Line2D([], [], color=c, lw=1.1, ls=(0, (3, 2)), label="Last step: RL (RISTA)"))
    hollow = [n for k, n in (("rl_pick", "RISTA (RL pick)"), ("sdpg", "ablation")) if k in keys]
    if hollow:
        hs.append(Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=c,
                         label="Hollow: " + " or ".join(hollow)))
    return hs


def save(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", OUT / f"{name}.png", "and .svg")


def two_panel(rs: list[dict], gx: str, gy: str, xlab: str, ylab: str, title: str, foot: str, name: str,
              y_floor: float | None = None) -> None:
    """Overview of every model (left) and a zoom on the top-right cluster (right), direct labels."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    ours = [r for r in rs if r["group"] in ("pipeline", "alt")]
    # Zoom box: the top-right cluster. x from 7 points below the median general mean of our models,
    # y from 6 points below the lowest y of our models in that range; models outside the box (stages
    # whose general mean drops, such as MT-v2 and SDPG, included) are labelled in the overview.
    x_cut = statistics.median(r[gx] for r in ours) - 7
    y_cut = min(r[gy] for r in ours if r[gx] >= x_cut) - 6
    inside = [r for r in rs if r[gx] >= x_cut and r[gy] >= y_cut]
    x_lo = min(r[gx] for r in inside) - 1
    y_lo = min(r[gy] for r in inside) - 1.5
    x_hi = max(r[gx] for r in inside) + 1.5
    y_hi = max(r[gy] for r in inside) + 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw={"width_ratios": [1, 1.1]})
    for ax in (a1, a2):
        style(ax)
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
    ex, ey = f"{gx}_2se", f"{gy}_2se"
    draw_points(a1, rs, gx, gy, ex, ey, lambda r: r["label"])
    a1.set_xlim(min(r[gx] for r in rs) - 4, 100)
    ymin = min(r[gy] for r in rs) - 4 if y_floor is None else y_floor
    a1.set_ylim(max(0, ymin), max(r[gy] for r in rs) + 6)
    box = a1.add_patch(Rectangle((x_lo, y_lo), x_hi - x_lo, y_hi - y_lo, fill=False, ec="#555555", lw=0.8,
                                 ls="--", zorder=1))
    zt = a1.text(x_lo, y_hi + 0.8, "zoomed at right", fontsize=6.5, color="#555555")
    draw_pipeline(a1, rs, gx, gy)
    leg = legend(a1, [g for g in GROUPS if any(r["group"] == g for r in rs)], pipeline_handles(rs), loc="best")
    pts1 = [(r[gx], r[gy], r["label"]) for r in rs if r not in inside]  # overview labels: outside the box
    a1.set_title("All models", fontsize=9, loc="left")
    pts2 = draw_points(a2, inside, gx, gy, ex, ey, lambda r: r["label"])
    draw_pipeline(a2, rs, gx, gy)  # arrows to stages outside the box leave through its edge
    a2.set_xlim(x_lo, x_hi)
    a2.set_ylim(y_lo, y_hi)
    stages = {o["key"] for o in OURS if o.get("stage") is not None}
    gone = [r["label"] for r in rs if r["key"] in stages and r not in inside]
    a2.set_title("Zoom: the top-right cluster" + (f" (pipeline arrows to {', '.join(gone)} leave through the edge)"
                                                  if gone else ""), fontsize=9, loc="left")
    fig.suptitle(title, fontsize=10.5, x=0.01, ha="left")
    fig.text(0.01, -0.035, foot, fontsize=7, color="#444444")
    fig.tight_layout()  # before the labels: their pixel offsets assume the final axes size
    place_labels(a1, pts1, avoid=[box, zt, leg])
    place_labels(a2, pts2)
    save(fig, name)
    plt.close(fig)


def fig1(rows: list[dict], mode: str) -> None:
    gx, gy = f"general_{mode}", f"cti_{mode}"
    rs = [r for r in rows if r["figure"] == "fig1" and r["plotted"] == "1"]
    kind = ("strict scorer" if mode == "strict" else
            "lenient re-score (one fixed fallback for every model: reply, then reasoning)")
    title = (f"General skills vs CTI on the selection sample, {kind}\n"
             "4,118 items: up to 300 per CTI benchmark (3,618), 100 per general benchmark (500); "
             "seed 42, one reply per item")
    foot = ("Error bars: 2 SE over items. Open models sample at their vendor's recommended settings; "
            "gpt-oss-120b, Nemotron-3.5-Super, DeepSeek-V4.1-Flash and GLM-5.3-Flash ran through an API at fp4, "
            "Qwen4 in its FP8 release, the rest in bf16.\nOur models, Gemma + DART-CTI and Qwen4 are their full-set "
            "seed-42 predictions restricted to the same item ids; our models were chosen on these items, which "
            "favours them slightly.")
    two_panel(rs, gx, gy, XLAB, YLAB, title, foot, f"fig1_selection_{mode}")


def fig2(rows: list[dict], mode: str) -> None:
    import matplotlib.pyplot as plt
    gx, gy = f"general_{mode}", f"cti_{mode}"
    rs = [r for r in rows if r["figure"] == "fig2" and r["plotted"] == "1"]
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    style(ax)
    lab = lambda r: f"{r['label']} [{'3 seeds' if r['seeds'].count('+') == 2 else 'seed ' + r['seeds']}]"  # noqa: E731
    pts = draw_points(ax, rs, gx, gy, f"{gx}_2se", f"{gy}_2se", lab)
    draw_pipeline(ax, rs, gx, gy)
    xs = [r[gx] for r in rs]
    ys = [r[gy] for r in rs]
    ax.set_xlim(min(xs) - 1.5, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
    leg = legend(ax, ["pipeline", "alt"], pipeline_handles(rs), loc="lower center")
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_ylabel(YLAB, fontsize=8)
    kind = "strict scorer" if mode == "strict" else "lenient re-score (reply, then reasoning)"
    n = rs[0]
    ax.set_title(f"Our models on the full public sets, {kind}\n{int(n['n_cti']):,} CTI items, "
                 f"{int(n['n_general']):,} general items; seeds 42, 43, 44 where available (item scores "
                 "averaged over seeds)", fontsize=9.5, loc="left")
    fig.text(0.01, -0.02, "Error bars: 2 SE over items (seed-averaged item scores). Seeds per model in brackets.",
             fontsize=7, color="#444444")
    fig.tight_layout()
    place_labels(ax, pts, fontsize=7, avoid=[leg])
    save(fig, f"fig2_ours_fullset_{mode}")
    plt.close(fig)


def fig3(rows: list[dict]) -> None:
    rs = [r for r in rows if r["figure"] == "fig1" and r["plotted"] == "1" and r["benchv2_task_mean"] is not None]
    if not rs:
        print("note: no model has both values; figure 3 skipped")
        return
    rs = [{**r, "benchv2_task_mean_2se": r["benchv2_2se"]} for r in rs]
    src = (OUT / "benchv2_source.txt").read_text().strip()
    if src.startswith(str(CTI19_CSV)):
        title = ("Our CTI-19 benchmark (19 tasks) vs general skills\n"
                 "CTI-19: seeds 42, 43, 44 where available, else seed 42; general: selection sample, seed 42, strict")
        foot = ("x: general mean on the selection sample (seed 42, strict), 2 SE over items. y: CTI-19 mean, equal weight "
                "over the 19 tasks (scripts/cti19_table.py, outputs/coordinator/cti19/cti19_seeds.csv), seeds averaged where "
                "present;\ny error bars are 2 SE of the seed-averaged CTI-19 mean where several seeds exist and are absent "
                "for one-seed models (paid API models and most open models).")
        ylab = "CTI-19 mean, % (19 tasks, equal weight)"
    else:  # bench_v2() fell back to the old benchmark v2 task mean because cti19_seeds.csv is absent
        tasks = src.split(" (tasks ", 1)[1].rstrip(")") if " (tasks " in src else "unknown tasks"
        k = len(tasks.split(", "))
        print(f"note: {CTI19_CSV} absent; figure 3 uses the old {k}-task benchmark v2 mean and is labelled so")
        title = (f"Old benchmark v2 task mean ({k} tasks) vs general skills\n"
                 "general: selection sample, seed 42, strict")
        foot = (f"x: general mean on the selection sample (seed 42, strict), 2 SE over items. y: benchmark v2 task mean, "
                f"equal weight over {k} tasks ({tasks}),\nfrom {src.split(' (')[0]}; y error bars are 2 SE combined "
                "from the per-task intervals. CTI-19 was not available (outputs/coordinator/cti19/cti19_seeds.csv absent).")
        ylab = f"Benchmark v2 task mean, % ({k} tasks, equal weight)"
    two_panel(rs, "general_strict", "benchv2_task_mean", XLAB, ylab, title, foot, "fig3_benchv2_vs_general", y_floor=0)


def plot(a: argparse.Namespace) -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    rows = read_rows()
    for mode in ("strict", "lenient"):
        fig1(rows, mode)
        fig2(rows, mode)
    fig3(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["compute", "plot", "all"])
    a = ap.parse_args()
    if a.cmd in ("compute", "all"):
        compute(a)
    if a.cmd == "plot":
        plot(a)
    if a.cmd == "all":
        subprocess.run([PLOT_PYTHON, str(Path(__file__).resolve()), "plot"], check=True)


if __name__ == "__main__":
    sys.exit(main())
