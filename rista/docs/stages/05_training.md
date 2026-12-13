# Stage 5: Model training

## Plan

Days: Sat Dec 5 to Tue Dec 8.

Output: PoC on the HPC (mid-train Sat, SFT Sun, RLVR Sun to Mon); final run in Halo on Modal or HF Jobs (Tue).

## Status

- **2026-12-09 (branch `stage5-combined`):** Combined `stage5-compare-train`, `stage5-rl`, `stage5-eval-harness`, and `stage5-training` onto `main` (`28cf54e`), resolved `docs/worklog.md` in timestamp order and removed 49 NUL bytes, added the three Hub backup entries (`stage4_midtrain_v1_chat`, `stage5_sft_rista_r9`, `stage4_sft_r4_label_arm`) to `data/manifests/datasets.yaml`, updated `PREEXISTING.md` from `801e72a`, and removed two trailing EOF blank lines in `outputs/stage5/compare/open_models_*.md`. Halo deadline updated to Dec 13 2026, 11:59 pm PT.
- **2026-12-09 (PR #6 review fixes on `stage5-combined`):** Archived all 32 tracked `outputs/` files on `stage5-outputs-archive` (`d558cac`), preserved them on local disk, untracked `outputs/` from git, and moved `stage3_test_cap300.txt`, `compare_set_v1.txt`, and `models.json` into `configs/subsets/` and `configs/open_models/`. Removed the two PoC-report path strings from `docs/stages/rista_reproduce.md` and corrected the `docs/worklog.md` check note. Fixed `scripts/stage5_open_models_table.py` (`lenient_of()` and rescued sum restricted to `t1`, `cti`, and `general`) and regenerated `open_models.md` on disk (4 rescued counts fixed, all at most 4,118; 0 score changes). Replaced deleted or temporary worker worktree paths across 39 `scripts/slurm/` scripts, 14 `configs/train/halo/` files, and `scripts/stage5_test_slices.py`; wrapped `.env` sourcing with `set +u` and preserved stderr in the 3 RL sbatch scripts; added `sigmahq.txt` handling in `scripts/stage5_final_full.py` (previously recorded numbers from this script predate this fix); and added `test19` and `final` to `scripts/stage5_api_guard.py`. See `docs/stages/rista_reproduce.md` for full Stage 5 training and RISTA reproduction details.

### Known issues (documented from PR #6 review, code unchanged)

- **I5 (`scripts/stage5_lenient_rescore.py`):** `items` is loaded only from `run/inputs`, so a model with a separate `general_run` (such as `base Gemma 4 26B-A4B`) skips `general` parse-failed rows; `score(..., truncated=False)` overrides `finish_reason == "length"`; and the MCQ fallback regex matches any standalone uppercase letter `A-J` in prose.
- **I6 (`scripts/stage5_overlap.py`):** reads only the last assistant turn (skipping earlier assistant turns in multi-turn SFT datasets), merges per-task template 13-grams into a single global filter instead of filtering per task, skips assistant `reasoning` (`extra`) in `record_ids`, and does not assert `BENCH.glob("*.jsonl")` is non-empty when `--eval-default` is set.
- **I7 (missing provenance and manifest fields):** `scripts/stage5_r9_combined.py` and `scripts/stage5_r6_label_rows.py` do not write `git_commit` or `git_dirty` provenance (`stage5_r6_label_rows.py` and `scripts/stage5_rl_items.py` also accept no `--seed`), and the three new Hub backup entries in `data/manifests/datasets.yaml` omit `train_ok` (plus `git_dirty`, `seed`, and `created` on `stage4_sft_r4_label_arm`).
- **I8 (Halo-derived template licence):** `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` is a modified copy of Halo's private `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` and requires Halo redistribution clearance before the repository is made public.

Smoke test of the training stack done (Sat Dec 5); results below, decisions D8 and D9 wait for the user.

- Container route works: the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` runs under Apptainer on the cluster for data preparation, 1-GPU LoRA and 4-GPU full fine-tuning with expert parallelism (DeepEP over NVLink).
- Render and loss mask pass for the SFT traces: the thinking tokens are trained.
- Throughput measured: LoRA on 1 H200 (SFT 9,300 tokens/s, raw text 12,800 tokens/s) and full fine-tune at EP=4 on 4 H200s (SFT 6,450, raw text 7,400 tokens/s per GPU).
- Frozen Stage 4 SFT (revision 5d4168b7) bakes with 0 rows dropped at 16,384: v1 23.56M tokens, v1-large 36.20M, render and mask correct (job 1853769).
- Raw-text loss explained: the instruction-tuned checkpoint scores any text outside its own reply turn badly (Halo, transformers and vLLM agree). Stage 4 rows score 2.1 to 3.0 as the reply to a title-only request in the hub's thinking-off format, against 4.2 to 5.4 as plain text. Raw-text continued pretraining is not recommended; chat-wrapped mid-training rows are.
- Halo's template renders a reply without reasoning without the empty thought channel, which costs about 5 nats per token. Fixed in `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` (checked by job 1853597).

## Container route on the HPC

Checked on GPU node <node> (job 1852995, Dec 5):

- Driver 580.95.05 with CUDA 13.0, which meets Halo's R580 requirement.
- Apptainer 1.4.3 (`/usr/bin/apptainer`, also `singularity`) is installed. The setuid mode is allowed in `/etc/apptainer/apptainer.conf`. enroot, pyxis, Podman and Docker are absent. The `srun --container` flag is Slurm's native OCI bundle option, not pyxis.
- Compute nodes reach the internet: HTTP 200 from huggingface.co, pypi.org and download.pytorch.org; public.ecr.aws answers (401 on the bare registry endpoint, which is normal before the token exchange).
- Locked memory and stack size are unlimited. Node-local `/tmp` has 833 GB free. `/dev/infiniband` is present.

The image was pulled to `$PROJECT_DIR/containers/halo_hopper-1.3.0.sif` (11.6 GB, about 11 minutes on a `prod` node, job 1852994). The Halo checkout at `$PROJECT_DIR/workspace/halo-competition/halo-private` is version 1.3.0, the same release as the image, and is bound over `/workspace` as Halo's `docker run` does. The run settings are in `scripts/slurm/stage5_halo_env.sh`: `--nv`, `--cleanenv` (keeps the host CUDA and NVHPC modules out), a node-local home and caches, `HF_HUB_OFFLINE=1` against `$PROJECT_DIR/hf_home`.

## Smoke data

`scripts/stage5_make_smoke_data.py` (seed 42, git `5c6a850`) read 149,296 Stage 4 r1 prediction rows (files still being written; 40,954 passing rows: correct, not a parse failure, `finish_reason` stop). It wrote, under `outputs/stage5/smoke/`:

- `sft_50.jsonl`: 50 traces, 3 per task (2 for t19), one sample per item, in the Stage 4 format `{"messages": [<system>, <user>, {"role": "assistant", "content": <reply>, "reasoning": <thinking>}], "id", "task", "source": "r1", "sample_idx"}`.
- `sft_1k.jsonl`: 1,000 traces spread across tasks, for timing only.
- `rawtext.jsonl`: 10,175 ATT&CK object descriptions (4.1M characters, about 1M tokens), for timing raw-text training only. Halo baked it with `--mode text --max_length 8192 --pack_sequences --packing_strategy bfd_split` into `baked_raw8192`.

## Render and loss mask

Template: `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true` and `assistant_message_template: "<|turn>model\n"`, as Halo's Gemma 4 RL recipes pin it. Result file: `outputs/stage5/smoke/render_mask_check.txt` (job 1853053).

- Prompt match: for 50 of 50 rows, the generation prompt rendered by the Halo template (no `reasoning_effort`) equals the hub template's render with `enable_thinking=True`, which is what the Stage 4 vLLM server used. A row renders as `<bos><|turn>system\n<|think|>\n{system}<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n<|channel>thought\n{reasoning}\n<channel|>{reply}<turn|>\n`.
- Loss mask, from the labels Halo's `prepare_dataset.py` baked (Halo's own render and completion-span code, the same function the training collator uses): on row 0 (5,233 tokens), tokens 0 to 258 (bos, system turn, user turn) are masked and tokens 259 to 5,231 are trained. The trained span is `<|turn>model\n<|channel>thought\n` + the full reasoning + `<channel|>` + the reply + `<turn|>`. The final newline is masked. The full reasoning text and the reply are inside the trained span; no system or user text is.
- Halo trains the assistant header `<|turn>model\n` along with the reply, so the model also learns to open its own turn. My first check expected the span to start at `<|channel>`, so it printed one FAIL. That was the check's mistake; the check now expects the header.
- No row of the 50 exceeded `max_length` 16,384. Halo drops rows longer than `max_length`; it does not truncate them.

## LoRA smoke and 1-GPU throughput

Job 1852996 on <node>, Dec 5 22:26 to 22:31 (5 minutes of one H200). Halo `scripts/training/sft.py` inside the image, configs in `configs/train/halo/`, logs in `outputs/stage5/smoke/logs/`. Settings shared by all three runs: LoRA r=64, alpha 128 on attention `q_proj`, `k_proj`, `v_proj`, `o_proj` (Halo's Gemma 4 LoRA recipe; 45,957,120 trainable parameters, 0.18% of 25.85B), learning rate 1e-4 with cosine decay and 2 warmup steps, `expert_parallel_size` 1, `attn_implementation` sdpa (Halo forces the mem-efficient kernel for Gemma's 512-wide global heads), gradient checkpointing, packing, seed 42. Base weights take 48.15 GB in bf16. Each run loads the model in about 1 minute.

| Run | Data | Tokens per step | Steps | Result |
| --- | --- | --- | --- | --- |
| `stage5_smoke_sft_lora` | `sft_50.jsonl` | one 16,384 pack | 12 | exit 0, loss 0.39 at step 1, 0.32 at step 12, adapter saved (`ckpt_sft_lora_50/checkpoint-12`, 119 MB) |
| `stage5_tput_raw_lora` | `baked_raw8192` | 2 x 8,192 | 25 | exit 0, loss 5.5 at step 1, about 2.2 to 3.2 from step 10 |
| `stage5_tput_sft_lora` | `sft_1k.jsonl` | one 16,384 pack | 25 | exit 0, loss about 0.4 throughout |

Throughput, from the progress-bar time and the logged token counters between step 5 and step 25 (steps 1 to 5 hold compile and warmup):

- Raw-text continued pretraining, LoRA, 1 H200: 319,900 tokens in about 25 s, about 12,800 tokens/s.
- SFT, LoRA, 1 H200: 326,900 tokens in about 35 s, about 9,300 tokens/s; 297,700 of them trained (loss-bearing), about 8,500 trained tokens/s.
- The progress bar rounds to whole seconds, so these are good to about 5%.
- Peak GPU memory (nvidia-smi, 15 s samples, includes the PyTorch cache) was 130.7 GB of 141 GB, so a 16,384 pack is close to the limit for LoRA on one GPU with this setup.

Full fine-tuning on 1 GPU was not run: 25.85B parameters need about 52 GB for bf16 weights, 52 GB for gradients and about 103 GB for AdamW state even with bf16 moments, which is more than 141 GB before activations.

## Full fine-tune at EP=4 (job 1852997, first attempt)

4 H200s on <node>, Dec 5 23:05 to 23:09 (3.5 minutes of 4 GPUs). `torchrun --nproc_per_node=4` inside the image, `expert_parallel_size` 4, `fp32_experts: true` as in Halo's Gemma 4 SFT example, AdamW at 5e-6, gradient checkpointing. The model loads in under a minute, and DeepEP's intranode NVLink backend comes up inside Apptainer, so expert parallelism works in the container.

Both runs ran out of GPU memory on rank 0 at the same place: transformers' `ForCausalLMLoss` copies the full-vocabulary logits to fp32 (`logits.float()`), which needs 16 GB at 16,384 tokens per GPU with Gemma's 262,144-token vocabulary. Halo turns its fused loss off for `Gemma4ForConditionalGeneration`, so this copy is not avoided. At the failure 105 GB was allocated, 16 GB reserved but unallocated, and 15 GB free.

| Run | Tokens per GPU per step | Steps done | Rough speed |
| --- | --- | --- | --- |
| Raw text, full | 2 x 8,192 (merged into one 16,384 row) | 6 of 20, OOM at step 7 | steps 2 to 6: 313k tokens in about 8 s, about 39,000 tokens/s for 4 GPUs, about 9,800 per GPU (plus or minus 15%: 4 steps, whole-second timer) |
| SFT, full | one 16,384 pack | 2 of 20, OOM at step 3 | step 2: 65k tokens in about 3 s, about 5,500 tokens/s per GPU (one step only) |

The raw-text loss at learning rate near 0 was again high (7.2 and 7.5 at steps 1 and 2, entropy 1.3 and 1.4), so full fine-tuning shows the same raw-text pattern as LoRA. SFT started at 0.40, as with LoRA.

### Rerun (job 1853446, 4 H200s on <node>, Dec 5 23:16 to about 23:22)

Changes: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for all runs (in `stage5_halo_env.sh`); raw text at one 8,192 row per micro-batch with 2 micro-batches per step (`gradient_accumulation_steps: 2`); SFT kept at 16,384 with a fallback to 12,288 (`stage5_tput_sft_full_ep4_12k.yaml`), which was not needed. Both runs completed all 20 steps with exit 0.

| Run (full fine-tune, EP=4, 4 H200s) | Tokens per GPU per step | Window | Tokens/s, 4 GPUs | Tokens/s per GPU |
| --- | --- | --- | --- | --- |
| Raw text | 2 micro-batches x 8,192 | steps 6 to 20: 893k tokens in about 30 s | about 29,800 | about 7,400 |
| SFT | one 16,384 pack | steps 6 to 20: 981k tokens in about 38 s | about 25,800 | about 6,450 (about 5,800 trained) |

Peak GPU memory (nvidia-smi, 15 s samples) was 135.9 GB of 141 GB, so full fine-tuning has little headroom at these lengths. 16,384 tokens per micro-batch works for full SFT. For raw text the rerun changed two things at once (allocator setting and micro-batch size), so 16,384 per micro-batch with `expandable_segments` is untested; the failed first attempt suggested about 9,800 tokens/s per GPU at that size, so 7,400 may be an underestimate. Timings come from the progress bar's whole-second clock over 15 steps, so take them as plus or minus 5%. SFT loss stayed at 0.37 to 0.40; raw-text loss fell from 7.2 to 2.4 over 20 steps.

## Raw-text `<bos>` and the Stage 4 SFT v1 bake

Job 1853333 (`prod`, 8 CPUs, 92 s). Report files: `outputs/stage5/smoke/text_bake_check.txt` and `outputs/stage5/stage4_v1_check/summary.txt`.

- Halo's text bake (`halo/data/pipeline/text_rows.py`, `build_text_row_processor`) tokenizes each document with `add_special_tokens=False` and appends `<eos>`. The packed rows of `baked_raw8192` hold 0 `<bos>` tokens (row 0: 16 documents, 16 `<eos>`, 0 `<bos>`). Gemma 4's tokenizer adds no `<bos>` even with its default `add_special_tokens=True`; only the chat template writes one. `--bos_token` renames the token and inserts nothing.
- Prefixing the literal string `"<bos>"` to each `text` gives exactly one BOS id (2) at the start of every document: in `baked_raw8192_bos` row 0 holds 16 `<bos>` and 16 `<eos>`, and each `<eos>` is followed by `<bos>`.
- Stage 4 SFT v1 (`CyberCTI-stage4/outputs/stage4/sft/v1/cti_traces.jsonl`, sha256 in `outputs/stage5/stage4_v1_check/input_sha256.txt`) through Halo's chat bake at `max_length` 16384 with the Gemma template: 0 of 6,487 rows dropped, 11,395,753 tokens, 10,076,690 trained (88.4%), mean row 1,757 tokens.

### `<bos>` A/B (job 1853334, 1 H200, 2 minutes)

The 25-step LoRA raw-text run repeated on `baked_raw8192_bos`. Steps 1 and 2 run at learning rate 0, so they measure the untrained model.

| Run | Step 1 loss / entropy / accuracy | Step 2 loss / entropy / accuracy | Mean loss, steps 16 to 25 |
| --- | --- | --- | --- |
| no `<bos>` | 5.54 / 1.12 / 0.43 | 8.52 / 1.37 / 0.24 | 2.60 |
| `<bos>` per document | 7.87 / 1.19 / 0.33 | 10.70 / 1.08 / 0.22 | 2.24 |
| SFT chat rows, for reference | 0.39 / 0.43 / 0.86 | 0.42 / 0.47 / 0.85 | 0.39 |

The A/B does not support a missing `<bos>` as the cause: the untrained loss is higher with `<bos>`. The later gap (2.24 against 2.60) comes from one seed and 25 steps with spiky gradients and proves little. On raw text the untrained model is confidently wrong (loss far above entropy), unlike SFT, where loss and entropy agree from step 1. The raw run is also the only one that used a pre-baked packed artifact (16 to 22 documents per 8,192-token row, `bfd_split`, two rows merged into one 16,384-token sequence because `per_device_train_batch_size` was 2; Halo states that document isolation is kept). Unexplained so far. Stage 4 holds the mid-training corpus at about 54M tokens of plain prose with fields for chat wrapping until this is explained.

### Rendering diagnostic (job 1853447, 1 H200 on <node>, about 4 minutes)

`scripts/slurm/stage5_diag.sbatch`: the first 64 documents of the timing corpus (MITRE ATT&CK catalog entries: a title line, then a description with markdown links such as `[Lazarus Group](https://attack.mitre.org/groups/G0032)` and `(Citation: ...)` markers), learning rate 1e-12 with LoRA B at zero, so every step measures the untrained model. 8 steps of one row each.

| Variant | Mean loss | Mean entropy | Mean accuracy |
| --- | --- | --- | --- |
| Plain text, one document per row | 5.20 | 1.14 | 0.45 |
| Plain text, packed (`bfd_split`, about 29k tokens in 2 rows) | 5.41 | 1.15 | 0.42 |
| `<bos>` + plain text, one document per row | 7.22 | 1.04 | 0.37 |
| Document as the assistant reply to "Write the MITRE ATT&CK knowledge base entry for {title}." (SFT path) | 8.39 | 1.10 | 0.32 |

Packing is ruled out: unpacked and packed agree. In the packed run the same two rows came back with identical numbers, which also shows the 1e-12 learning rate leaves the model unchanged. Neither `<bos>` nor chat wrapping lowers the loss on this text. The cause is still open. Two confounds remain: every high-loss run scores ATT&CK markup, and every high-loss run scores short documents (150 to 600 tokens) from position 0 or near it, while the low-loss SFT runs score Gemma's own text after a masked prompt of about 259 tokens. No loss has been computed outside Halo's forward path yet. With entropy about 1.1 and accuracy 32 to 45%, the missed tokens must average roughly 9 to 12 nats, near the uniform 12.5 nats of the 262,144-token vocabulary, which is more than hard text alone usually explains.

### Cause found (jobs 1853492, 1853568, 1853590, Dec 5 23:26 to 23:40, 1 H200 each, about 2 minutes each)

**Halo is not the cause.** A plain transformers pass (`scripts/stage5_ref_loss.py`, eager attention, no Halo code, job 1853492) gives the same losses as Halo: ATT&CK documents 5.96, Stage 4 rewritten rows 4.74 (Halo 5.8 on its 8 steps of the same file). vLLM 0.32 with transformers 5.25.1 (`scripts/stage5_vllm_loss.py`, `prompt_logprobs` on the same token IDs, job 1853568) agrees with both: plain-English passages 6.69 against 6.72, SFT prompt part 9.65, SFT reply 0.37. So the numbers are a property of the model, not of the training stack.

**The untrained instruction-tuned model scores plain text badly, even text it wrote.** Mean loss, untrained model (vLLM unless noted):

| Text | Loss |
| --- | --- |
| Three well-known plain passages (Declaration of Independence, a phishing definition, a Python description), no `<bos>` / with `<bos>` | 6.69 / 5.74 |
| ATT&CK catalog documents, no `<bos>` / with `<bos>` | 5.34 / 7.25 |
| The prompt part of SFT rows (system and user turns) | 9.65 |
| The reply part of SFT rows (Gemma's own thinking and answer) | 0.37 |

The per-token dump (`outputs/stage5/diag/ref_loss_tokens.txt`) shows confident misses of 15 to 26 nats, and up to 40 nats on the first words after `<bos>`, far beyond the uniform 12.5 nats. The model behaves as a language model almost only inside its own reply turn.

**In their generation format, Stage 4's rows score well** (job 1853590, `scripts/stage5_gen_context_rows.py` and `scripts/stage5_tokenize_chat_rows.py`, 32 rows of `sample64_r1`, vLLM, hub chat template with thinking off, which inserts an empty `<|channel>thought\n<channel|>` before the reply). Reply loss only:

| Form | Exact generation request (source record in the prompt) | Title-only request ("Write a short lesson about {title}.") | Plain text, no template |
| --- | --- | --- | --- |
| QA | 0.10 | 2.09 | 4.18 |
| Lesson | 0.22 | 3.03 | 5.35 |
| Analysis | 0.16 | 2.53 | 5.05 |
| Paraphrase | 0.10 | 2.66 | 4.86 |

Reading: with the source record in the prompt the reply is close to a copy (0.1 to 0.2), so training on it teaches rewriting, not knowledge. Under a title-only request the loss (about 2.1 to 3.0) measures what the model does not already know about the entry, which is the signal mid-training is meant to add. As plain text about 2 more nats per token go to the model relearning plain-text prediction, which the 25-step raw runs showed as the fast early drop (7.2 to 2.4) and the large early gradient norms (up to 594). That part teaches nothing about CTI. That it also moves the model away from its chat behaviour is an inference from these untrained-model losses; no trained raw-text model was evaluated.

**Recommendation for the mid-training rendering (for the user and Stage 4):** render each mid-training row as a single chat turn: a short user request built from the title and form (no source record), the rewrite as the assistant reply with thinking off, trained through the same SFT path and template as the traces (loss on the reply only). Raw-text continued pretraining is not recommended for this instruction-tuned checkpoint. The template needs a fix (next section). Stage 4 built this rendering locally as `midtrain/corpus/v1-chat/` (169,078 rows, 5 phrasings per form, `reasoning_effort: "off"`, not pushed).

Caveat on data quality: Stage 4's judge on a 10k sample found at least one statement the source record does not support in 23.2% of rows (48.3% of analysis rows, 23.2% lesson, 11.1% QA, 7.2% paraphrase). Under title-only requests the model is trained to state the reply's facts from the title alone, so those statements become facts it learns to assert. The full judge of analysis and lesson rows (about 23 USD) or dropping the analysis form is the user's choice before any mid-training run.


### The empty thought channel (job 1853593, 1 H200, about 1 minute)

Same 32 Stage 4 rows, title-only request, reply loss under vLLM, three renderings of the same turn (`scripts/stage5_tokenize_render_ab.py`):

| Rendering before the reply | Reply loss |
| --- | --- |
| Hub template, thinking off: `<|turn>model\n<|channel>thought\n<channel|>` | 2.57 |
| No channel: `<|turn>model\n` (what Halo's `gemma4-reasoning-effort.jinja` renders for a turn without reasoning) | 7.59 |
| Thinking on (`<|think|>` system turn, Halo's default in SFT) and no channel | 8.13 |

The empty thought channel is required: without it the model is about 5 nats per token off on every reply token. The channel's own 4 tokens are cheap (the prompt sums differ by about 0.05 nats per added token), so keeping them in the trained span is harmless. This also explains the 8.39 of the chat variant in job 1853447. Halo's SFT path never passes `enable_thinking` (only `tools` and a per-row `reasoning_effort`, `halo/data/conversation.py:186`), so every row renders with thinking on, and a reply without reasoning gets no channel. The Sunday SFT traces all carry reasoning and are not affected; any SFT or mid-training row without reasoning is.

Fix (not committed): `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja`, a full copy of Halo's template (from the private `halo-private` checkout, so committing it to this repo needs the user's say; a small patch applied at job time is the alternative) with two changes. A row whose `reasoning_effort` is `off` renders with thinking off (no `<|think|>`, no effort line), and a model turn without reasoning under thinking off gets the empty channel before its content. Rows select it through Halo's `reasoning_effort_field`. CPU check job 1853597 (`scripts/stage5_check_thinkoff_render.py`, 1 minute) passed:

- 20 of 20 SFT trace rows render byte-identical under the original and the copy.
- 32 of 32 title-only Stage 4 rows with `reasoning_effort: off` render exactly as the hub's thinking-off generation prompt plus the reply plus `<turn|>`.
- The Halo chat bake (`--reasoning_effort_field reasoning_effort`, completion-only labels) drops 0 of 32 rows, masks the user turn, and trains `<|turn>model\n<|channel>thought\n<channel|>`, the reply and `<turn|>`.

### Chat-wrapped mid-training, LoRA throughput (job 1853608, 1 H200 on <node>, 2 minutes)

25 LoRA steps (same recipe as the SFT throughput run) on 1,000 random rows of Stage 4's `midtrain/corpus/v1-chat` first build (`shuf` with a fixed random source), template `configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja` with `reasoning_effort_field: reasoning_effort`, packed at 16,384 tokens, config `configs/train/halo/stage5_tput_midtrain_chat_lora.yaml`. Exit 0.

- Step 1: loss 2.73, entropy 0.61, accuracy 0.60, gradient norm 5.1. The raw-text path started at loss 5.5 to 7.2 with gradient norms up to 594 (full fine-tune).
- Loss falls to about 1.5 to 1.6 by step 25 (gradient norm about 0.35), with entropy rising toward the loss (0.6 to 1.4), so the model's over-confidence on this text is being corrected.
- Throughput, steps 5 to 25: 319,500 tokens in about 26 s, about 12,300 tokens/s (11,400 trained tokens/s). The rows are short (about 330 tokens), so packs cost less attention than the long SFT traces.
- Peak GPU memory 87.5 GB of 141 GB.

## Prices for the final run (read Dec 5)

- Modal (modal.com/pricing): H200 $0.001386 per second, about $4.99 per GPU-hour; CPU $0.0000131 per physical core per second and memory $0.00000222 per GiB per second on top. Region selection costs 1.15 to 1.75 times the base price.
- Hugging Face Jobs (huggingface.co/docs/hub/jobs-pricing): 1x H200 $5.00, 2x $10.00, 4x $20.00, 8x $40.00 per hour, billed per minute while starting or running. Default job timeout is 30 minutes.
- Credits: Modal $200 buys about 40 H200-hours of GPU time (about 5 hours of 8x H200 before CPU and memory charges); HF $262 buys 52 H200-hours (6.5 hours of 8x H200).

## Frozen Stage 4 SFT bake (job 1853769, Dec 6)

Stage 4 froze SFT on RISys-Lab/CyberCTI-SFT at revision 5d4168b739c5f15fefc9c7e91cf464b6f7b4ce7e. Job 1853769 (`prod`, 16 CPUs, 2.5 minutes) checked the sha256 of both local copies against Stage 4's manifest, baked them with Halo (chat mode, completion-only labels, `max_length` 16384, the thinking-off template copy) and ran `scripts/stage5_check_sft_v1.py`. Outputs are in `outputs/stage5/sft_v1/`.

| File | Rows | Dropped at 16,384 | Tokens | Trained | Length p50, p90, p99, max |
| --- | --- | --- | --- | --- | --- |
| `sft/v1` | 8,046 | 0 | 23.56M | 21.90M (92.9%) | 1,543, 8,506, 14,960, 16,125 |
| `sft/v1-large` | 16,207 | 0 | 36.20M | 32.90M (90.9%) | 1,154, 5,135, 14,206, 16,125 |

- Every row of both files renders byte-identical under Halo's original template and the thinking-off copy, so either template gives the same SFT data. Every message has exactly `role`, `content` and `reasoning`.
- Every row has trained tokens. Row 0 masks the system and user turns and trains from `<|turn>model\n<|channel>thought\n` through the closing `<turn|>`.
- Frozen v1 is 2.5 times the 9.4M tokens the first estimate assumed, because the 2,011 general rows (Gemma replies with thinking on, p50 6,831 tokens) were added after the sample I baked on Dec 5. The estimate below is updated.
- Stage 4 correction (Dec 6 01:25): the 25% general cap counts rows, not tokens. General rows are 61.8% of trained tokens in v1 (math alone 52.5%, 1,209 rows of about 9,500 tokens) and 49.1% in v1-large; CTI trained tokens are 8.35M and 16.7M. Their totals (21.8M and 32.8M trained) agree with this bake. Decision 4 intended general data at 20 to 30% of the mix, so Stage 4 is building token-capped variants (general at most 25% of trained tokens, math rows dropped first) for their user to choose; revision 5d4168b stays unchanged. A capped v1 would be about 11M trained tokens and a capped v1-large about 22M, which brings SFT cost back near the first estimate.
- Token-capped variants (Stage 4 commit 7a8890a, local, not on the Hub; byte-identical row subsets of the frozen files) baked and checked by job 1853778 (`prod`, 16 CPUs, 4 minutes). sha256 matched, 0 rows dropped, every row renders identically under both templates, every row has trained tokens, row 0 masked correctly in all four:

| Variant | Rows | Tokens | Trained | Length p50, p90, p99, max |
| --- | --- | --- | --- | --- |
| `v1-tok25` | 6,923 | 12.75M | 11.19M (87.8%) | 1,254, 3,782, 9,871, 15,944 |
| `v1-tok30` | 7,006 | 13.55M | 11.99M (88.5%) | 1,272, 3,998, 11,686, 15,971 |
| `v1-large-tok25` | 15,109 | 25.54M | 22.35M (87.5%) | 1,058, 3,429, 11,239, 16,105 |
| `v1-large-tok30` | 15,269 | 27.15M | 23.93M (88.2%) | 1,070, 3,598, 12,245, 16,105 |

## Final-run estimate and recommendations (Dec 5, for the user)

Data per epoch: Stage 4 mid-training v1 as chat rows is about 54M tokens (50.69M reply tokens plus about 20 request tokens per row over 169,078 rows). Frozen Stage 4 SFT v1 is 23.56M tokens and v1-large 36.20M (job 1853769, above). The first version of this estimate used 9.4M for SFT v1, from the CTI-only sample before the general rows were added; updated Dec 6.

Speeds used: LoRA mid-training 12,300 tokens/s per H200 (measured on chat-wrapped v1-chat rows, job 1853608) and LoRA SFT 9,300 (measured on traces); full fine-tune 6,450 tokens/s per H200 (measured on SFT traces at EP=4 on 4 GPUs) for both, so the full mid-training figure is borrowed from the trace run and is probably pessimistic for the shorter mid-training rows. Scaling to 8 GPUs was not measured; assume these per-GPU speeds within about 30%. The SFT speeds come from CTI traces (mean 1,757 tokens); the long general rows cost more attention per token at 16,384, so SFT may run somewhat slower.

| Run on 8 H200s | Mid-training, 1 epoch (54M) | SFT v1, 2 epochs (47M) | Training GPU-hours | With setup (about 15 minutes of 8 GPUs per job, 2 jobs) | Cost at $5 per H200-hour |
| --- | --- | --- | --- | --- | --- |
| LoRA | about 9 min | about 11 min | about 2.6 | about 7 | about $33 |
| Full fine-tune | about 17 min | about 15 min | about 4.3 | about 8 | about $41 |

With SFT v1-large instead (2 epochs, 72M tokens): SFT about 16 min LoRA and 23 min full, totals about $37 and $47. With Stage 4's token-capped variants (above), 2 epochs of SFT take about 6 min LoRA and 8 min full for `v1-tok25`, about 11 and 17 min for `v1-large-tok25`; totals about $30 and $37 (`v1-tok25`), about $34 and $42 (`v1-large-tok25`). The 30% variants add about $1.

Setup (image pull, 48 GB model download, model load, a 52 GB full checkpoint save) costs more than the training itself, so the final run should keep the model and checkpoints on a persistent volume and run mid-training and SFT in as few jobs as possible. RLVR is not included in this estimate. Either credit covers the training several times over: Modal $200 is about 40 H200-hours, HF $262 about 52.

**D8, platform (recommendation: Modal, HF Jobs as fallback).** Halo documents Modal and ships a minimal Modal app for an SFT recipe on its image (`agent-docs/infrastructure/docker.md`, Modal section), and the image carries the `modal` extra. Modal gives up to 8 H200s in one container on one machine (`gpu="H200:8"`, modal.com/docs/guide/gpu), which full fine-tuning needs for expert parallelism over NVLink; the guide warns that more than 2 GPUs per container can wait longer to start. A Modal volume keeps the 48 GB weights and the checkpoints between runs, so the download is paid once, and billing is per second. HF Jobs has more credit and a flat price but no Halo documentation, and its 30-minute default timeout must be raised. Modal adds CPU and memory charges and a 1.15 to 1.75 times multiplier if a region is pinned; both are small next to the GPU price.

**D9, LoRA or full (recommendation: full fine-tune if mid-training is in the plan, LoRA if the final run is SFT only).** Halo's Gemma 4 LoRA recipe adapts only the attention projections (0.18% of the parameters) and leaves the MoE expert layers frozen, and LoRA is known to absorb much less new knowledge than full fine-tuning in continued pretraining (Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024, arXiv 2405.09673: in continued pretraining full fine-tuning learned clearly more, even against high LoRA ranks, while LoRA forgot less). Mid-training exists to add knowledge, so it wants full fine-tuning. The cost difference is about $8 with SFT v1 and about $10 with v1-large. Earlier tonight I leaned toward LoRA because the first full fine-tune attempt ran out of memory; the rerun fixed that, which changes the recommendation. What is tested for full fine-tuning: 20 training steps at EP=4 with 16,384-token packs. Not tested: saving and reloading a full checkpoint (size and save time under `fp32_experts` unknown, about 52 GB expected in bf16), serving any trained checkpoint, 8-GPU scaling, and multi-GPU LoRA. Sunday's first run should save and reload early. Risks: thin memory headroom (135.9 of 141 GB) and more forgetting, which the low learning rate of Halo's example (5e-6) and the dev-set evaluation should watch. For SFT alone, LoRA (1 GPU per run, 119 MB adapters) is enough and faster to iterate.

Serving note from Stage 4's eval worker (checked Dec 6, reported by Stage 4): Gemma 4 26B-A4B has `attention_k_eq_v` on its 5 full-attention layers, and vLLM 0.32's native LoRA does miss the `k_proj` delta on V there; the worker's `v_proj` patch fixes it. Merged weights match transformers plus adapter within the transformers-to-vLLM difference, so serve LoRA checkpoints as merged weights (or with that patch).

Preview LoRA SFT (run by the eval worker under Stage 4's user's overnight instruction, not by this session; reported Dec 6 by Stage 4): `v1-tok25`, 1 epoch = 98 steps at gradient accumulation 8, 23.5 minutes on 1 H200, loss 0.354 over the first 10 steps and 0.318 over the last 10. Dev mean over 17 tasks (300-row caps, same settings as the base reference) 0.4746 against base 0.4689 (+0.006, twice the standard error 0.013, so not separated). Tasks t06 +0.025, t12 +0.022, t13 +0.014 flagged up, none down; general slice 0.906 against 0.899; parse failures 9 of 6,986 against 5 for base. The measured LoRA SFT speed works out to about 9,000 tokens/s (12.75M tokens in 23.5 minutes), matching the 9,300 used above. Caveats: attention-only LoRA, one seed, one epoch. Tables: `CyberCTI-stage4/outputs/stage5/eval/README.md`.

## Log

- Dec 5 20:48: jobs submitted. Prepare (A, `prod`) 1852994, probe (B) 1852995, 1-GPU smoke (C) 1852996, 4-GPU throughput (D) 1852997.
- Dec 5 21:01: A failed after the pull and the data step. The raw-text bake refused 8 shards without a test split, and the check script looked for `train/shard_*` while an unsharded bake writes `train/`. Fixed both (1 shard, both layouts read). The data step now keeps existing files so a rerun does not pick different rows from the growing Stage 4 files. Resubmitted as 1853053; moved the dependencies of C and D to it (`scontrol update`, no cancellation).
- Dec 5 21:03: 1853053 completed: render and mask check as above, raw-text bake done.
- Dec 5 22:26 to 22:31: 1852996 completed. LoRA smoke and both 1-GPU throughput runs exited 0 (results above). Mean GPU utilization over the 5 minutes was 24% because three model loads of about 1 minute each sit inside it; the training steps themselves keep the GPU busy.
- Dec 5 22:44: `<bos>` A/B 1853334 completed (above); it did not confirm the `<bos>` explanation. Told Stage 4, which holds its corpus at about 54M tokens.
- Dec 5 22:50: an editing command of mine started a bare `python3 -` on the login node by mistake. It ran no code (it waited on standard input) and I stopped it at once; the file edit it was part of was redone with the editor.
- Dec 5 23:05 to 23:09: 4-GPU job 1852997 ran; both full fine-tune runs ran out of memory on the fp32 logits copy (above). Rerun prepared, waiting for approval.
- Dec 5 23:16: user approved the rerun and the diagnostic ("Proceed, please keep iterate until successful"). Rerun 1853446 completed both full fine-tune runs (above). Diagnostic 1853447 completed all four variants (above).
- Dec 5 23:22: sent Stage 4 the full fine-tune raw-text speed (about 7,400 tokens/s per GPU) and the interim diagnostic result; asked for 64 rows of their rewritten corpus.
- Dec 5 23:25: a second stray `python3 -` started on the login node inside an editing command, with standard input from /dev/null; it exited at once and ran no code. Same cause as at 22:50: a leftover prefix in a shell command.
- Dec 5 23:26 to 23:40: diagnostic iterations 1853492 (transformers reference and Halo on Stage 4 rows), 1853568 (vLLM cross-check), 1853576 and 1853582 (failed: a vLLM token-ID type error hidden by an output filter, then logged), 1853590 (Stage 4 rows in generation context). Cause found (above).
- Dec 5 23:42: rendering A/B 1853593 (above): the empty thought channel is required. Drafted the thinking-off template copy; CPU check 1853597 submitted.
- Dec 5 23:46: template check 1853597 passed (above).
- Dec 5 23:50: chat-wrapped mid-training LoRA throughput 1853608 (above); estimate updated.
- Dec 6 01:13: Stage 4 sent the frozen SFT revision. Bake and check 1853769 (`prod`, 16 CPUs) completed in 2.5 minutes (above); estimate updated for the larger SFT.
- Dec 6 01:16: a third stray `python3 -` started on the login node, this time from a placeholder command with an empty heredoc; it ran no code. Edits since then go through the editor only.
- Dec 6 01:25: Stage 4 reported that general rows are 61.8% of v1's trained tokens and is building token-capped variants; recorded above. No bake until they send the paths.
- Dec 6 01:35: Stage 4 sent four token-capped variants; bake and check 1853778 passed for all four (above); estimate updated.
- Dec 6 01:45: Stage 4 reported that, under their user's overnight instruction, the eval worker (worktree `CyberCTI-s5-eval`) is running a labelled preview: 1 epoch LoRA SFT on 1 H200 on `v1-tok25` from copies of this stage's env script and smoke config, then a dev-set eval against the base model, output under `CyberCTI-stage4/outputs/stage5/preview/`, done by 05:30. Not run by this session and not the Sunday SFT. I sent config notes (remove `max_steps: 12`, fewer saves, own paths, gradient accumulation, merged weights or a vLLM LoRA check for serving, matching eval settings).
- Dec 6 04:48: Stage 4 reported the preview result and the verified vLLM LoRA serving issue; recorded above the log.
- Dec 6 06:47: Stage 4 relayed their user's 06:30 answer ("try all and compare" on local GPUs, fewer CPUs per GPU, a MINERVA DART baseline for the Dec 7 report). Under it, Stage 4's worker T (worktree `CyberCTI-s5-train`, branch `stage5-compare-train`) trains LoRA and full fine-tune (EP=4) on DART, `v1-tok25` and `v1-large-tok25`, and the eval worker adds MINERVA dev, AthenaBench and CTIBench. This session runs no GPU jobs until my user answers. Sent notes: memory headroom and `expandable_segments`, an early save, reload and serve check, the thought-channel format for DART rows without reasoning, a stated token or epoch budget, decontamination of DART against the eval sets, about 4 CPUs per GPU, and the merge route for LoRA eval.
- Dec 6 06:55: Stage 4 confirmed DART rows carry reasoning (`response_analysis`, median about 370 characters, empty in 1.9% of rows, which worker T drops), so both arms train and evaluate with thinking on and the same template; T will run the 5-step save, reload and serve check first. I suggested decoding one baked DART row to confirm the thought channel and noting the shorter reasoning in the table.
