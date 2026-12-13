# Benchmark scale-up Phase 2, task K: the shared labelling kit

Branch `naufalso/bsu2-kit`. Package `src/cybercti/benchlabel/`, config `configs/benchmark_scaleup_judges.yaml`, tests `tests/test_benchlabel_*.py`. Outputs under `$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/kit/` (written by the kit worker) and `phase2/ledger/` (the shared spend ledger). Judge outputs are benchmark test labels only, never training data.

## Step 1: calls, ledger, votes (READY_CALLS)

### Voters and prices

All prices are USD per million tokens, read on Dec 10 2026 from the providers' own pages. The pages are saved in `kit/prices_20261210/` with URL, HTTP status and fetch time in `fetch_log.jsonl`; `python -m cybercti.benchlabel prices --dir ...` parses them and checks the yaml against them (all match). The keyless OpenRouter model list is kept as a reference only and agrees for every model below.

| Voter | Provider | Model ID | Input | Cached input | Output | Source |
|---|---|---|---|---|---|---|
| V1 | openai (api.openai.com) | gpt-6.2-sol | 2.00 | 0.10 | 10.00 | platform.openai.com/docs/pricing, Standard table |
| V2 | meta (api.meta.ai) | muse-spark-1.3 | 1.25 | 0.15 | 4.25 | developer.meta.ai/docs/pricing-rate-limits, Standard mode |
| V3 | baseten (inference.baseten.co) | deepseek-ai/DeepSeek-V4-Pro-0813 | 1.32 | 0.132 | 3.96 | baseten.co/pricing, Model APIs |
| V3_flash (alternate) | baseten | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.30 | 0.007 | 1.20 | baseten.co/pricing |
| V1_meta (alternate, if OpenAI fails) | meta | muse-wonder-1.0 | 4.00 | 0.20 | 20.00 | developer.meta.ai/docs/pricing-rate-limits |

OpenAI also bills prompt cache writes (gpt-6.2-sol 2.50 for a 30 minute write); usage reports `cache_write_tokens`, and the kit prices them at that rate. gpt-6.2-sol is the cheapest OpenAI model of the 6.2 generation on the Standard table; gpt-6.2-astra (8/40) is four times the price. Batch prices are half but asynchronous, so they do not fit the runner. Meta `-contributor` models are cheaper but let Meta train on the content; the kit refuses them.

The model lists (GET /v1/models, free) are in `kit/models_20261210/`: OpenAI lists gpt-6.2-sol, Meta lists muse-spark-1.3 and muse-wonder-1.0, Baseten lists both DeepSeek models. The Baseten base URL is `https://inference.baseten.co/v1`.

### Caps and limits

Caps over pilot and scale together: OpenAI 90, Meta 90, Baseten 40 USD. Track sub-caps: OpenAI and Meta A 62, D 6, E 14, B 0, reserve 8; Baseten A 28, D 3, E 6, B 0, reserve 3. Call spacing: OpenAI and Meta 300 requests per minute with 8 calls in flight, Baseten 10 per minute with 4 in flight, shared by every process on every node. Baseten's response headers report a limit of 120 requests for V4 Pro and 15 for V4.1 Flash; the kit keeps 10 per minute as the task asks. Every voter has `max_tokens` 8192, which also bounds the reservation.

### What the kit does

- `ledger.Ledger`: one append-only JSONL per provider in `phase2/ledger/`. Before each call it reserves the worst case (estimated input tokens, at 3 characters per token, times the input price plus max_tokens times the output price) and refuses the call when settled spend plus open reservations plus this reservation would pass the provider cap or the track sub-cap. After the call it settles the real cost; a failed call settles at the reservation. A settle above the reservation is booked and counted as an overrun. A reservation left open by a killed process keeps counting; after `stale_s` it is booked at its reserved amount. A response without a usage field stops the provider (`STOPPED_<provider>`), and so do more than 5 errors after retries in the last 50 calls (rate-limit failures do not count) and an `insufficient_quota` reply.
- `locking.shared_lock`: an fcntl record lock on `<provider>.lock` plus a thread lock. Tested across nodes (below). An mkdir lock with a stale timeout is the configured fallback (`ledger.lock_mode: mkdir`).
- `client.ProviderClient`: OpenAI-compatible chat completions with the SDK's own retries off. Each attempt takes a shared rate slot first. 429 is retried with backoff (Retry-After when given), 5xx, timeouts and connection errors up to 4 times, other 4xx not at all. A retry after a timeout, a dropped connection or a 408 may follow a billed attempt, so each such attempt is booked at the reservation on top of the call's cost (`possibly_billed_usd` in the settle event). The reply body is parsed after the retry loop, so a billed reply that is not JSON is booked as an error and not sent again. Keys are read inside the process from the project .env, one variable at a time, and key text is redacted from every error string. Banned judges are refused at config load and before every call: any `-contributor`, Gemma or CyberCTI model ID, any OpenAI model on a host other than api.openai.com, and any OpenRouter host.
- Cost: the provider's cost field when the response has one (none of the three does), else the price table. Reasoning tokens are inside `completion_tokens` for all five models (total tokens equal prompt plus completion in every smoke response), so they are not added again (`reasoning_in_completion: true`).
- `votes.VoteRunner`: see the example below.
- `python -m cybercti.benchlabel status` prints spend, open reservations and headroom per provider and track.

### Lock test across nodes

Six processes, three on each of two nodes (<node> and <node>), reserved and settled 0.01 USD against a 3.00 USD test ledger until the cap refused, then took 40 shared rate slots each at 0.05 s spacing (`kit/locktest/fcntl_run1/check.json`). Result: 300 reservations accepted in all (51, 48, 44, 53, 50, 54 per process), 300 reserve and 300 settle events, every reservation with one reserve and one settle, no broken line, settled 3.00, and no two rate slots closer than 0.05 s. The negative control ran the same code with the lock removed (`kit/locktest/nolock_run1/check.json`): 4 broken lines, 3 reservations without a settle, and 5 of the 6 processes crashed because their own reservation had vanished from the file. fcntl therefore holds across nodes on shared storage, and the kit uses it.

### Smoke test

One short request per variant (plain, and `response_format: json_object`) per model, track `reserve`, max_tokens 1024 (`kit/smoke/run1/smoke.jsonl` and the raw responses next to it). All 10 calls returned valid JSON, a usage field and `finish_reason: stop`.

| Voter | Model | Variant | Seconds | Input | Output | Reasoning | USD |
|---|---|---|---|---|---|---|---|
| V1 | gpt-6.2-sol | plain | 3.5 | 81 | 34 | 0 | 0.00050 |
| V1 | gpt-6.2-sol | json_object | 2.1 | 81 | 40 | 0 | 0.00056 |
| V2 | muse-spark-1.3 | plain | 6.2 | 82 | 880 | 836 | 0.00384 |
| V2 | muse-spark-1.3 | json_object | 5.7 | 82 | 742 | 698 | 0.00326 |
| V3 | DeepSeek-V4-Pro-0813 | plain | 2.6 | 157 | 231 | 192 | 0.00112 |
| V3 | DeepSeek-V4-Pro-0813 | json_object | 6.2 | 157 | 344 | 305 | 0.00157 |
| V3_flash | DeepSeek-V4.1-Flash-1017 | plain | 4.8 | 104 | 148 | 115 | 0.00021 |
| V3_flash | DeepSeek-V4.1-Flash-1017 | json_object | 10.2 | 117 | 119 | 86 | 0.00018 |
| V1_meta | muse-wonder-1.0 | plain | 3.2 | 82 | 367 | 323 | 0.00767 |
| V1_meta | muse-wonder-1.0 | json_object | 2.9 | 82 | 320 | 276 | 0.00673 |

Total smoke spend 0.0256 USD (OpenAI 0.0011, Meta 0.0215, Baseten 0.0031). Every provider reports reasoning tokens in `completion_tokens_details.reasoning_tokens`. gpt-6.2-sol at `reasoning_effort: medium` used no reasoning tokens on this trivial question; it is expected to on real items. Baseten seconds include the wait for the shared 6 s call spacing. Meta returns no reasoning text, DeepSeek returns it in `reasoning_content`, and the kit saves it in the raw file.

### How a track uses it

Merge the commit named in `kit/READY_CALLS` into the track branch, then, inside an srun with `PYTHONPATH=src`:

```python
from cybercti.benchlabel.votes import EvidenceChecker, attack_ids, json_parser, run_votes

# requests.jsonl: {"item_id", "task", "messages", "prompt_version", "source_excerpt", ...} per line
summary = run_votes(
    "$PROJECT_DIR/.../phase2/trackA/pilot/requests.jsonl",
    track_dir="$PROJECT_DIR/.../phase2/trackA/pilot",   # votes go to <track_dir>/votes/
    track="A",                                   # the ledger sub-cap that pays
    parser=json_parser(required=["technique"]), # reply {"technique": ..., "evidence": [...]}
    evidence_checker=EvidenceChecker(source_field="source_excerpt", catalog_ids=attack_ids()),
)
```

The runner calls V1, V2 and V3 on every request, writes `votes/votes.jsonl` in the common format, the raw responses under `votes/raw/<voter>/`, failed or refused calls to `votes/call_errors.jsonl` (they are retried on the next run), and a summary `votes/run_<time>.json`. Running it again skips done (item_id, voter) pairs, so a voter that starts late or a stopped run is completed by running it again. A reply that does not parse is re-asked once. With `json_mode=True` (the default) every call asks for a JSON object, so the prompt must say "JSON". Only one runner per track folder runs at a time. A parser or checker written by the track takes the same arguments as the ones above. To use the fallback voter set, pass `voters=["V1_meta", "V2", "V3"]`.

### Tests

`tests/test_benchlabel_calls.py` (22 tests, mocked client, no paid calls): ledger arithmetic and refusal by provider cap, track sub-cap and unknown track; state shared between instances; overrun booking; stale reservations and late settles; the concurrency limit; the error stop and its sliding window; a partial line from a crash; the lock under 4 processes with 3 threads each; the mkdir lock; the client's cost, stop on missing usage, 429 and 5xx retries, error settle at the reservation and the quota stop; banned models; usage and price parsing with cached, cache-write and reasoning tokens; key reading and redaction; the price page parsers; and the vote runner's resume, re-ask, error handling, folder check and cap stop. Run on prod: 22 passed.

## Step 2: majority, sheets, provisional items (READY)

### What it does

- `majority.majorities(votes, label_fn, kind)`: recomputed from `votes.jsonl` each time, so votes of a late voter count. `label_fn(answer)` comes from the track (for example `lambda a: a["technique"]`). Single label (`kind="single"`): the majority is the label of at least 2 of the 3 votes; agreement `unanimous`, `2_of_3` or `split`. Set-valued (`kind="set"`): the majority set holds the elements chosen by at least 2 votes; `unanimous` when all 3 votes equal it, `2_of_3` when exactly two do, `split` otherwise. An unparsed or missing vote agrees with nothing. Strings are compared stripped and upper-cased. `agreement_shares(rows)` gives the item count and the share of each class per task and over all. `review_rows(...)` builds the review rows of the common format from the requests, votes, majorities and anchor IDs.
- `sheets.export_review(rows, track_dir, build, track)` writes `<track>/review/<build>/review_<track>.xlsx`, `review_<track>.csv` and `review_<track>_anchors.csv`, and refuses to overwrite. Sheet `review`: item_id, task, subset, source_excerpt, question, then per voter `<V>_model_id`, `<V>_answer`, `<V>_evidence`, then majority_label, agreement, label_source, `wc_flag` when a row has one, then the empty reviewer, decision, corrected_label, note, then any `extra_columns` a row names (for example Track B's actor_name_leak, software_name_leak, other_leak). Sheet `anchor_blind`: item_id, task, subset, source_excerpt, question, reviewer, the blind columns (default `blind_label`; a row may set `anchor_columns`, for example `["blind_sentence_ids"]` for t18), note. Anchor items appear only in the anchor sheet. Both sheets have a frozen header row, wrapped text and set column widths; `decision` has a list validation (accept, correct, reject). Cell text is cut at 32,000 characters with a note, characters XML 1.0 forbids are removed, and every cell is written as text (a cell starting with `=` stays text). In the csv files a cell starting with `=`, `+`, `-` or `@` gets a leading quote so a spreadsheet program does not read it as a formula; the importer removes it. After writing, the workbook is opened again with openpyxl and every cell is compared with what was written.
- openpyxl: version 3.1.5 with et_xmlfile 2.0.0, installed through srun on prod with `uv pip install --no-deps --target $PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/pylib --python $PROJECT_DIR/workspace/CyberCTI/.venv/bin/python openpyxl==3.1.5 et_xmlfile==2.0.0` (coordinator approval). The shared .venv is unchanged. `sheets.py` adds that folder to `sys.path` only when it writes a workbook; every other part of the kit, the importer included, imports without openpyxl (tested in a fresh interpreter). `sheets.read_xlsx` reads a workbook with zipfile and ElementTree.
- `review.import_review(filled, review_rows, out_dir)` reads a filled xlsx (both sheets) or the two csv files and writes a new `import_<time>/` folder with `decisions.jsonl` (item_id, task, sheet, reviewer, decision, corrected_label, note, extra column values, source file and its sha256), `errors.jsonl` (unknown or repeated item IDs, an anchor in the review sheet or the reverse, a decision other than accept, correct or reject, a decision without a reviewer, correct without a corrected label, a corrected label with another decision, a row filled in without a decision), `anchor_differences.jsonl` and `summary.json`. A blind anchor label becomes the decision: accept when it equals the AI majority, correct with the blind label when it differs. Labels are compared after normalisation (JSON parsed when possible, strings upper-cased, lists and comma-separated text as sets); a track can pass its own comparison. The summary gives per task the decision counts, Cohen's kappa of the AI majority against the human label (accepted and corrected items) and the anchor agreement (blind label against the AI majority). A row left empty is not reviewed yet and is not an error.
- `review.draw_anchors(candidates, track_dir, n_per_task=30, seed=20261210)` draws the anchors once per task from all gated candidates `{item_id, task, subset}`, stratified by subset (proportional, at least one per subset when 30 allows), and records them in `<track>/anchors.json` with the seed and counts. A task already in the file keeps its draw; a new task is added and the previous file is kept as `anchors.json.<time>.prev`. `review.anchor_ids(track_dir)` returns the anchor IDs for `review_rows`.
- `items.make_provisional_item(...)` and `items.validate_provisional(item)`: a `cybercti.schema.Item` with split test, an ID prefixed `v2p-` (added when missing), never a frozen ID, and `meta.extra` with benchmark_version `v2-provisional`, label_source, a new subset (never `frozen_v1`), subject with all seven keys, drafting_models (not empty for an AI label), prompt_version, agreement, human_review `pending`, cluster and known_limit when given. An item without `gate: {subject: pass, text: pass, gate_version}` is refused. `items.write_provisional(items, path)` validates all, refuses repeated IDs and never overwrites.
- `assemble.assemble(build_id, new_item_files, decisions_files=..., known_limits_files=...)` writes `phase2/benchmark_v2_provisional/<build_id>/tasks/tNN_test.jsonl` and `manifest.json`, and refuses a build ID that exists. Each frozen test item is copied (the frozen file is read only) with benchmark_version, label_source `source_original`, subset `frozen_v1` and its known_limit from the tracks' `known_limits.jsonl` rows `{task, item_id, known_limit}`; its other `meta.extra` fields stay. New items are validated again. With decisions: reject removes the item, correct replaces the answer (the corrected label must be the task's full answer JSON unless the track passes `apply_label`) and keeps the AI answer as `ai_majority_answer`, accept keeps it; both set label_source `ai_majority_human_verified` and human_review `accepted` or `corrected`, unless the decision row names its own `label_source` and `human_review` (the 11 Sigma rule writing items: `ai_translated_user_approved_ai_assisted` and `user_approved_ai_assisted`). The manifest records counts per task, subset and label source, every input file with its sha256, the decisions applied per task, decisions that matched no build item, and the git commit.
- CLI: `python -m cybercti.benchlabel export --rows ROWS.jsonl --track-dir D --build B --track A` and `python -m cybercti.benchlabel import --filled F.xlsx --rows ROWS.jsonl --out D/review/B`.

### How a track uses step 2

```python
from cybercti.benchlabel.majority import agreement_shares, majorities, review_rows
from cybercti.benchlabel.review import anchor_ids, draw_anchors
from cybercti.benchlabel.sheets import export_review

draw_anchors(gated_candidates, track_dir)                 # once, before the first export
maj = majorities(f"{track_dir}/votes/votes.jsonl", lambda a: a["technique"], kind="single")
shares = agreement_shares(maj)
rows = review_rows(requests, f"{track_dir}/votes/votes.jsonl", maj, anchor_item_ids=anchor_ids(track_dir))
export_review(rows, track_dir, build="pilot1", track="A")
# after people fill the sheet:
#   python -m cybercti.benchlabel import --filled .../review_A_filled.xlsx --rows .../review_rows.jsonl --out .../review/pilot1
```

Items go through the gate, then `items.write_provisional`, then `assemble.assemble` with the decisions file when there is one.

### Tests

`tests/test_benchlabel_review.py` (16 tests): single and set majorities with unparsed votes and a late voter; agreement shares; review rows; the xlsx round trip (write with openpyxl, read back with the standard library, compare cell by cell, including a formula-like cell, a leading dash, a forbidden control character, non-Latin text, a line break and a 40,000 character cell), the frozen header, the list validation, the anchor sheet without votes, extra and anchor columns, the csv files equal to the sheets, and the refusal to overwrite; the kit importing without openpyxl; the importer's decisions, errors, anchor conversion, anchor differences and kappa; Cohen's kappa and label normalisation; the anchor draw (stratified, stable, a task added later); the provisional item rules; and an assembler build with reject, correct, accept, a known limit, the frozen file unchanged and a second build refused. Run on prod with step 1's tests (24): 40 passed.

### Changes after review (in the READY commit, which supersedes 98b3275 for step 1)

- Alternate voters fill a slot: `V3_flash` fills V3 and `V1_meta` fills V1. Their vote rows carry the slot as `voter` and the config name as `voter_name`, so majorities, review rows and resume work unchanged. Two voters for one slot are refused, and `majorities` raises on a vote whose voter is not V1, V2 or V3.
- A reservation left open by a killed process frees its concurrency place after `live_s` (request timeout plus 60 s) and keeps counting toward the caps until `stale_s`. Before this, a killed Baseten runner held all four places for 70 minutes.
- Any exception from a track's parser is a parse failure, and any exception from its checker gives `evidence_ok: false` with `evidence_error`, so a bug in track code never loses a paid call.
- `validate_provisional` also runs the task registry check (task registered, split allowed, answer in the task's reply format), and the assembler validates every item again after a correction.
- `assemble.label_answer(key, kind)` turns a label as a person types it (`T1133`, `TA0001, TA0002`, or a JSON list or answer object) into the answer JSON; a track passes it, or its own function, as `apply_label`. The default accepts only a full answer object. A test runs the whole chain: votes, majorities, review rows, export, fill, import, assemble.
- The frozen t01 to t03 items carry `label_source: ctid_mappings_explorer` in Stage 3; the copy keeps it as `stage3_label_source`.
- Empty sheet cells are written as empty cells (they were empty inline strings). `read_xlsx` is tested on a hand-built workbook with shared strings, a rich-text entry, a number, a boolean, a missing row and missing trailing cells, as spreadsheet programs save it.
- `attack_ids()` reads `data/raw/catalogs/attack/enterprise-attack.json`, which is ATT&CK 20.1 (`x_mitre_version` 20.1).

### Limits and open points

- A provider stop is permanent and covers every track: six errors after retries in the last 50 calls from one track stop the provider for all. The kit has no resume command; clearing a stop needs a person (a new ledger event and moving the stop file aside) and the orchestrator's decision.
- On Dec 10 at 10:08 UTC Meta stopped this way: muse-spark-1.3 rejected 7 of Track A's first 26 prompts with HTTP 400 `content_policy_violation` ("the prompt triggering our content management policy"). These are refusals of individual CVE prompts, not outages. Each was booked at its reservation (about 0.05 USD) although a filtered prompt is probably not billed. The orchestrator decided the handling below.
- Real calls so far (ledger, Dec 10): gpt-6.2-sol used 59 reasoning tokens per call on average at medium effort (26 of 102 calls none), with about 8,400 input and 160 output tokens and 0.0029 USD per call; muse-spark-1.3 used about 3,350 reasoning tokens and 0.023 USD per call; DeepSeek V4 Pro about 2,760 reasoning tokens and 0.013 USD per call. No call settled above its reservation.
- Baseten reports 120 requests per minute for V4 Pro and 15 for V4.1 Flash in its headers, against the 12 the task names; the kit keeps 10 per minute shared by tracks A, D and E, which is about 600 calls an hour.
- `assemble` builds only the tasks that have new items unless `tasks` is given.
- No spreadsheet program has opened an exported workbook (no LibreOffice on the cluster); openpyxl and the standard-library reader both read it back. Opening one in Excel or LibreOffice is left for people.
- Step 3 (White Circle) is skipped for now on the orchestrator's instruction (pilots first).

## Content refusals and substitutes (Dec 10 decision)

After Meta's stop the orchestrator decided: a content refusal is not an error, and every item keeps three votes where a substitute can give one.

- The client turns HTTP 400 `content_policy_violation` into the outcome `content_refused`. It settles at the reservation (the rule for a call without usage) and does not count toward the error stop.
- The vote runner writes a final row for the refused route (answer null, `refused: content_policy`, the provider's error text) and then asks the substitutes of the slot in order, as listed under `substitutes` in the yaml. For slot V2 the order is `V2_wonder` (meta muse-wonder-1.0, which may share the filter) and then `V2_terra` (openai gpt-6.1-terra). A substitute row records its own model ID, `voter: V2`, `voter_name` and `substitute_for: V2`. A later run never asks a refused route again; it goes on with the next route of the chain.
- `majorities` uses, per slot, the last vote that is not a refusal. A slot refused on every route leaves the item with two votes; its agreement is `two_votes_only` (full review, never a quick accept), the majority label is shown when the two votes agree, and `has_majority` says whether they do. Each majority row lists `refused_slots` and `substitutes`. In the review sheet the slot's columns show the substitute's model ID, or `refused: content_policy (no substitute answered)`.
- Refusals and substitutions are counted apart from API errors: per run in the summary (`content_refused`, `content_refused:<model>`, `substituted`, `substituted_by:<model>`, `refused_on_every_route`), and per task by `majority.refusal_counts(votes)`. `agreement_shares` adds `items_with_refused_slot` and `items_with_substitute`.
- `Ledger.unstop` and `python -m cybercti.benchlabel unstop --provider P --reason R` clear a stop: an `unstop` event in the ledger, the error window emptied, and the stop file renamed to `STOPPED_<provider>.<time>.cleared`. It is used only on the orchestrator's decision.

### The OpenAI substitute: gpt-6.1-terra

gpt-6.1-terra is in the live OpenAI model list. Its model page (developers.openai.com/api/docs/models/gpt-6.1-terra, saved as `prices_20261210/openai_model_gpt-6.1-terra.html`) gives Standard prices of 1.00 input, 0.05 cached input, 1.25 cache writes and 5.00 output per million tokens, half of gpt-6.2-sol; the OpenRouter reference agrees. It supports `reasoning_effort` (medium is used) and has a June 2026 knowledge cutoff. gpt-6-luna is ten times cheaper (0.10 / 0.01 / 0.50) but a much smaller model, so it is not used for labels. Smoke test (`kit/smoke/run2_terra/`): two calls, both valid JSON with usage, 81 input and 70 or 77 output tokens of which 30 or 34 reasoning, 2.9 and 3.1 seconds, 0.00043 and 0.00047 USD.

### Tests

Three more tests in `tests/test_benchlabel_calls.py`: a content refusal is booked at the reservation and does not stop the provider, and `unstop` clears a stop and the error window; the runner's substitute chain (refused by the voter, answered by the first substitute; refused on every route; nothing asked again on the next run), the `two_votes_only` majority, the refusal counts and the review rows; and the OpenAI model page parser. All 43 kit tests pass on prod.
