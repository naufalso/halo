# RISTA: Post-Training a Reasoning Model into a Cyber Threat Intelligence Generalist

Naufal Suryanto, Pengfei Li, Sicheng Zhang, Muzammal Naseer  
RISys-Lab, Khalifa University, UAE  
Team lead: [@naufalso](https://github.com/naufalso)  
[White Circle Halo Competition](https://whitecircle.com/halo/competition), track ft-gemma. Trained with Halo 1.3.0.

**RISTA** (Robust Intelligence Security Threat Analysis; repository `CyberCTI`, Python package `cybercti`) post-trains `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) across four full fine-tuning stages into a cyber threat intelligence (CTI) generalist. It maps vulnerabilities, detections, and attack descriptions to MITRE ATT&CK, CWE, CAPEC, and CVSS, attributes activity to publicly named threat groups, writes cited actor profiles, and generates executable Sigma detection rules.

## Public releases

All model weights, exact training datasets, and the CTI-19 benchmark are public under `RISys-Lab` ([Hugging Face collection](https://huggingface.co/collections/RISys-Lab/rista-robust-intelligence-security-threat-analysis)):

| Artifact | Hugging Face repo | Details |
| --- | --- | --- |
| Final model (RISTA) | [RISys-Lab/RISTA-Gemma-4-26B-A4B](https://huggingface.co/RISys-Lab/RISTA-Gemma-4-26B-A4B) | Stage 4 RL (GRPO step 200), bfloat16, thinking on by default |
| Stage 3 checkpoint (SFT-2) | [RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT2](https://huggingface.co/RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT2) | 92,500 reasoning-trace rows, 2 epochs, bfloat16 |
| Stage 2 checkpoint (SFT-1) | [RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT1](https://huggingface.co/RISys-Lab/RISTA-Gemma-4-26B-A4B-SFT1) | 301,203 short-answer rows (299,845 within 16K filter), 1 epoch, bfloat16 |
| Stage 1 checkpoint (MT) | [RISys-Lab/RISTA-Gemma-4-26B-A4B-MT](https://huggingface.co/RISys-Lab/RISTA-Gemma-4-26B-A4B-MT) | 591,333 domain rewrite and general replay rows, 1 epoch, bfloat16 |
| Training datasets | [RISys-Lab/RISTA-Datasets](https://huggingface.co/datasets/RISys-Lab/RISTA-Datasets) | 6 Parquet configs (`mt`, `sft1`, `sft1_cc_by_sa`, `sft2`, `sft2_cc_by_sa`, `rl`), 100% exact trained rows |
| CTI-19 benchmark | [RISys-Lab/RISTA-Benchmark](https://huggingface.co/datasets/RISys-Lab/RISTA-Benchmark) | 19 CTI tasks (4,011 test items), dev splits, and 6 re-hosted public sets |

## Results

All numbers are evaluated with thinking enabled, served through vLLM 0.32.0 (temperature 1.0, top_p 0.95, top_k 64, max 16,384 new tokens) across three sampling seeds (`42`, `43`, `44`). Differences are paired over items with 2 standard errors in parentheses:

| Benchmark suite | Gemma 4 Base | RISTA | RISTA minus Base |
| --- | ---: | ---: | ---: |
| CTI-15 (equal weight across 15 public CTI sets) | 63.1 | 70.5 | +7.3 (0.9) |
| CTI-15 (item-weighted, 17,791 items) | 69.5 | 77.7 | +8.1 (0.4) |
| CTI-19 (4,011 items, mostly post-cutoff) | 41.9 ± 1.2 | 47.2 ± 1.2 | +5.2 ± 0.8 |
| General guardrails (5 benchmarks: IFEval, MMLU-Pro, MATH-500, BFCL, XSTest) | 91.9 | 91.0 | -0.9 (0.6) |

Stage-by-stage progression on the public suite (3 seeds, thinking on):

| Stage | CTI-15 (equal weight) | CTI-15 (item-weighted) | General mean |
| --- | ---: | ---: | ---: |
| Gemma 4 Base | 63.1 | 69.5 | 91.9 |
| Stage 1: MT | 60.3 | 67.3 | 76.0 |
| Stage 2: SFT-1 | 54.9 | 59.0 | 67.3 |
| Stage 3: SFT-2 | 69.9 | 77.5 | 90.7 |
| Stage 4: RISTA (RL) | 70.5 | 77.7 | 91.0 |

Note: MT and SFT-1 were trained with thinking off, so strict thinking-on scoring understates their intermediate scores because replies often leave answers inside the reasoning channel.

## How to use RISTA

**Thinking mode.** Keep thinking on. The released chat template (`configs/release/chat_template_thinking_on.jinja`, installed in all four Hugging Face model repos) turns thinking on by default (`enable_thinking` defaults to `true`). All evaluations used temperature `1.0`, `top_p=0.95`, `top_k=64`, and up to `16,384` new tokens. If you turn thinking off (`enable_thinking=False`), avoid strict JSON-only prompts on reasoning-heavy tasks, because the model answers immediately without working and loses accuracy there.

### vLLM (recommended)

Serve the model with the Gemma 4 reasoning parser and 32,768 context length:

```bash
vllm serve RISys-Lab/RISTA-Gemma-4-26B-A4B \
  --reasoning-parser gemma4 \
  --max-model-len 32768 \
  --language-model-only
```

Query the OpenAI-compatible server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="RISys-Lab/RISTA-Gemma-4-26B-A4B",
    messages=[
        {"role": "system", "content": "You are a cyber threat intelligence analyst."},
        {
            "role": "user",
            "content": "Which MITRE ATT&CK technique best matches this procedure: "
            "the actor used rundll32.exe to execute a malicious DLL export?",
        },
    ],
    temperature=1.0,
    top_p=0.95,
    max_tokens=16384,
    extra_body={"top_k": 64},
)
print(response.choices[0].message.content)
```

### Transformers

```bash
pip install -U transformers torch accelerate
```

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "RISys-Lab/RISTA-Gemma-4-26B-A4B"
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")

def text(s):
    return [{"type": "text", "text": s}]

messages = [
    {"role": "system", "content": text("You are a cyber threat intelligence analyst.")},
    {
        "role": "user",
        "content": text(
            "Which MITRE ATT&CK technique best matches this procedure: "
            "the actor used rundll32.exe to execute a malicious DLL export?"
        ),
    },
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
).to(model.device)
input_len = inputs["input_ids"].shape[-1]
outputs = model.generate(**inputs, max_new_tokens=16384)
response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
print(processor.parse_response(response, prefix=inputs["input_ids"]))
```

Message content is passed as text parts (`[{"type": "text", "text": ...}]`), matching how vLLM renders prompts during evaluation (plain string content omits one trailing space after the system prompt).

## Installation

Evaluation, data processing, and scoring run in two Python 3.12 `uv` environments (pinned evaluation dependencies are in `configs/modal/eval_client_requirements.txt` and `configs/modal/eval_vllm_requirements.txt`):

```bash
# Client, data builders, and scorers
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.9.1" "torchvision==0.24.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[dev]"

# vLLM serving environment
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python "vllm==0.32.0" pyarrow openai huggingface-hub pyyaml pydantic
uv pip install --python .venv-vllm/bin/python -U "transformers>=5.22"
uv pip install --python .venv-vllm/bin/python --no-deps -e .
```

## How to evaluate RISTA

### 1. Prepare catalogs and benchmarks

Download the reference catalogs (ATT&CK STIX, CWE, CAPEC, CVSS 4.0 tables) and build the public benchmark JSONL files under `data/processed/benchmarks/`:

```bash
.venv/bin/python scripts/download_catalogs.py
.venv/bin/python scripts/build_actor_benchmarks.py
.venv/bin/python scripts/build_core_cti_benchmarks.py
.venv/bin/python scripts/build_cti_extraction_benchmarks.py
.venv/bin/python scripts/build_general_safety_benchmarks.py
```

For CTI-19 (`t01_test.jsonl` to `t19_test.jsonl`, including `sigmahq_t10_test.jsonl` and `sigmahq_t11_test.jsonl`), fetch the test splits from `RISys-Lab/RISTA-Benchmark` into `CTI19_DIR` and place `sigmahq_t10_test.jsonl` / `sigmahq_t11_test.jsonl` in `BENCH_DIR`.

### 2. Run the 3-seed evaluation suite

[scripts/reproduce_eval.sh](scripts/reproduce_eval.sh) serves each model with vLLM 0.32.0, scores both the 22-benchmark public suite and CTI-19 across seeds `42`, `43`, and `44`, and writes the paired comparison tables under `outputs/reproduce/`:

```bash
# Inspect commands and check required inputs without starting a server
scripts/reproduce_eval.sh --dry-run eval rista RISys-Lab/RISTA-Gemma-4-26B-A4B

# Evaluate Base and RISTA (1 GPU each) and generate tables
scripts/reproduce_eval.sh eval base base
scripts/reproduce_eval.sh eval rista RISys-Lab/RISTA-Gemma-4-26B-A4B
scripts/reproduce_eval.sh table rista
```

By default `reproduce_eval.sh` passes `--tokenizer google/gemma-4-26B-A4B-it` (pinned revision) with thinking enabled to match our reported runs. Pass `TOKENIZER=none` to use the tokenizer and chat template stored inside the model repo directly.

### 3. Direct CLI evaluation

To score any subset of benchmarks against an already-running OpenAI-compatible server:

```bash
.venv/bin/python -m cybercti.eval \
  --benchmark ctibench_mcq,athenabench_rms \
  --catalog-dir data/raw/catalogs \
  --model ckpt \
  --base-url http://localhost:8000/v1 \
  --api-key-env OPENAI_API_KEY \
  --seeds 42,43,44 \
  --temperature 1.0 \
  --max-tokens 16384 \
  --reasoning-parser gemma4 \
  --extra-body '{"top_k": 64, "top_p": 0.95}' \
  --output-dir outputs/eval_custom
```

### 4. Generate fresh CTI benchmark items

To generate deterministic CTI task items from local source repositories and catalogs under `data/raw/` using a date cutoff:

```bash
.venv/bin/python -m cybercti.data.build --tasks all --cutoff 2025-07-01 --seed 42 --out-dir outputs/fresh_items
```

## How to train RISTA (Halo 1.3.0)

All four stages are full fine-tunes (`seed: 42`, `max_length: 16384`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) run inside the Halo 1.3.0 containers:

- **Trainer image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (with Halo's `competition` branch `whitehalo==1.3.0` mounted at `/workspace`).
- **Rollout server image (Stage 4 RL only):** `public.ecr.aws/whitecircle/halo:vllm-0.32.0`.

Download the exact training data from `RISys-Lab/RISTA-Datasets` (6 Parquet configs) and export to Halo JSONL (adding `reasoning_effort: "off"` for MT/SFT-1 and rebuilding `reward_ref` for RL):

```python
import json
from pathlib import Path
from datasets import load_dataset

out = Path("data_jsonl")
out.mkdir(exist_ok=True)

for cfg in ["mt", "sft1", "sft1_cc_by_sa", "sft2", "sft2_cc_by_sa"]:
    ds = load_dataset("RISys-Lab/RISTA-Datasets", cfg, split="train")
    with open(out / f"{cfg}.jsonl", "w", encoding="utf-8") as f:
        for r in ds:
            msgs = [{k: v for k, v in m.items() if v is not None} for m in r["messages"]]
            row = {"id": r["id"], "messages": msgs}
            if cfg in ("mt", "sft1", "sft1_cc_by_sa"):
                row["reasoning_effort"] = "off"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

rl_ds = load_dataset("RISys-Lab/RISTA-Datasets", "rl", split="train")
with open(out / "rl.jsonl", "w", encoding="utf-8") as f:
    for r in rl_ds:
        rw = json.loads(r["reward"])
        if "kind" in rw:
            ref = {"id": r["id"], "task": r["task"], **rw}
        else:
            ref = {
                "id": r["id"],
                "task": r["task"],
                "split": "train",
                "prompt": r["prompt"],
                "answer": rw["answer"],
                "meta": {
                    "source": r["source"],
                    "source_id": rw.get("source_id") or r["id"],
                    "date": rw.get("date"),
                    "license": r["license"],
                    "generator_version": "rista-release",
                    "train_ok": True,
                    "extra": rw.get("context") or {},
                },
            }
        row = {"id": r["id"], "task": r["task"], "prompt": r["prompt"], "reward_ref": json.dumps(ref, ensure_ascii=False)}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
```

Update the local path keys (`model_name_or_path`, `dataset`, `chat_template`, `output_dir`, and `rewards[].catalog_dir` / `tokenizer_path` for RL) in each config under `configs/train/halo/` before launching:

| Stage | Config | File rows | Epochs | Thinking | LR / Schedule | Steps | Hardware |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| Stage 1: MT | `configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml` | 591,333 | 1 | off | 1e-5, cosine | 5,077 | 4x H200 (15.2 GPU-h) |
| Stage 2: SFT-1 | `configs/train/halo/scaleup_sft_stage1_v3_full.yaml` | 301,203 (299,845 after 16K filter) | 1 | off | 1e-5, cosine | 2,644 | 4x H200 (8.6 GPU-h) |
| Stage 3: SFT-2 | `configs/train/halo/scaleup_sft_stage2_v5_ep2_full.yaml` | 92,500 | 2 | on | 1e-5, cosine | 4,060 | 4x H200 (11.7 GPU-h) |
| Stage 4: RL (GRPO) | `configs/train/halo/scaleup_rl_v5_grpo.yaml` | 3,200 prompts (8 rollouts) | 2 | on | 1e-6, constant | 200 | 5x H200 (66.5 GPU-h) |

### Stages 1 to 3 (MT, SFT-1, SFT-2)

Run sequentially inside `hopper-1.3.0` (`cd /workspace` for the Halo checkout, with `<REPO>` pointing to your clone of this repository) on 4 GPUs, chaining each stage from the previous stage's final checkpoint:

```bash
torchrun --standalone --nproc_per_node=4 scripts/training/sft.py \
  <REPO>/configs/train/halo/scaleup_midtrain_v2d_g30_full.yaml

torchrun --standalone --nproc_per_node=4 scripts/training/sft.py \
  <REPO>/configs/train/halo/scaleup_sft_stage1_v3_full.yaml

torchrun --standalone --nproc_per_node=4 scripts/training/sft.py \
  <REPO>/configs/train/halo/scaleup_sft_stage2_v5_ep2_full.yaml
```

### Stage 4 (Online GRPO RL)

On a 5-GPU node, start the vLLM rollout server on GPU 4 inside `halo:vllm-0.32.0`, then launch the GRPO trainer on GPUs 0 to 3 inside `halo:hopper-1.3.0` with `<REPO>/src` on `PYTHONPATH`:

```bash
# GPU 4 (inside halo:vllm-0.32.0)
CUDA_VISIBLE_DEVICES=4 VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL \
vllm serve <SFT2_CHECKPOINT> --port 8000 --tokenizer google/gemma-4-26B-A4B-it \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto \
  --max-model-len 16384 --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --enable-prefix-caching --seed 0

# GPUs 0-3 (inside halo:hopper-1.3.0)
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=/workspace:<REPO>/src \
HALO_VLLM_GENERATION_TIMEOUT_SECONDS=3600 DIST_NCCL_TIMEOUT_MINUTES=60 \
NCCL_IB_DISABLE=1 NCCL_P2P_LEVEL=NVL OMP_NUM_THREADS=4 \
torchrun --standalone --nproc_per_node=4 <REPO>/scripts/stage5_rl_online.py \
  <REPO>/configs/train/halo/scaleup_rl_v5_grpo.yaml \
  --max_steps=200 --output_dir=<OUT_DIR> --vllm_server_port=8000 --vllm_group_port=18000
```

See [docs/reproduce.md](docs/reproduce.md) for complete Docker launch flags, dataset SHA-256 checksums, chat templates, checkpoint-selection rules, and per-benchmark expected scores.

## Repository layout

- `src/cybercti/`: Task definitions and deterministic generators (`tasks/`), catalog loaders (`catalogs/`), strict/lenient scorers and Sigma executor (`scoring/`), evaluation runner (`eval/`), and RL reward hook (`rl_reward.py`).
- `configs/`: Task registry (`tasks.yaml`), Halo training configs (`train/halo/`), chat templates (`train/templates/`, `release/chat_template_thinking_on.jinja`), and evaluation lists.
- `scripts/`: Catalog downloaders, benchmark builders, dataset release scripts, `reproduce_eval.sh`, and `stage5_rl_online.py`.
- `tests/`: Unit and integration tests for schemas, catalogs, scorers, eval runner, and benchmark builders.
- `docs/reproduce.md`: Detailed reproduction guide.

<details>
<summary>Project docs and development logs</summary>

- [00 Overview](docs/00_overview.md)
- [01 Competitions](docs/01_competitions.md)
- [02 Tasks](docs/02_tasks.md)
- [03 Rewards](docs/03_rewards.md)
- [04 Training recipe](docs/04_training_recipe.md)
- [05 Compute and environment](docs/05_compute_and_environment.md)
- [06 Data sources and licensing](docs/06_data_sources_and_licensing.md)
- [07 Benchmarks](docs/07_benchmarks.md)
- [08 Stage plan](docs/08_stage_plan.md)
- [Decisions](docs/decisions.md)
- [Worklog](docs/worklog.md)
- [Stage status files](docs/stages/)

</details>

## License

Our code, training configs, data pipelines, and evaluation harness (separate from Halo) are licensed under Apache-2.0; see [LICENSE](LICENSE). The released models follow the license of `google/gemma-4-26B-A4B-it` (Apache-2.0 with the Gemma 4 license terms), and third-party datasets keep their respective licenses.

## Citation

```bibtex
@misc{suryanto2026rista,
  title={RISTA: Post-Training a Reasoning Model into a Cyber Threat Intelligence Generalist},
  author={Suryanto, Naufal and Li, Pengfei and Zhang, Sicheng and Naseer, Muzammal},
  year={2026},
  institution={RISys-Lab, Khalifa University},
  url={https://huggingface.co/RISys-Lab/RISTA-Gemma-4-26B-A4B}
}
```
