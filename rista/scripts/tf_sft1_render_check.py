"""TF-SFT1 render check: a training row must render as the served eval prompt plus the reply. CPU only.

For each checked row of the train file, renders
  eval:  the Gemma 4 hub template of the base snapshot (what vLLM serves with --tokenizer <base>), the prompt turns
         as OpenAI text parts (as vLLM passes them), add_generation_prompt, enable_thinking false for a row with
         reasoning_effort "off" and true otherwise;
  train: the training template (--template, as Halo renders it: string content, reasoning_effort passed when set).
and requires train == eval + [thought channel with the row's reasoning, thinking-on rows only] + reply + "<turn|>\\n",
byte for byte. Also counts how the v5 replay rows render under the Halo template used for v5 Stage 2 (--old-template)
compared with --template.

Usage (vLLM venv, which carries transformers; CPU node):
  .venv-vllm/bin/python scripts/tf_sft1_render_check.py --train FILE --template T --old-template T0 --base SNAP --out J
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def as_parts(msgs: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in msgs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--old-template", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--replay-sample", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(a.base)
    tpl = Path(a.template).read_text()
    old = Path(a.old_template).read_text()
    res = {"checked": 0, "identical": 0, "by_kind": {}, "first_failures": [], "replay_old_vs_new": {}}
    replay_seen = 0
    old_same = old_space_only = old_other = 0
    with open(a.train, encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            is_pair = r["id"].startswith("tf1_")
            if not is_pair:
                if replay_seen >= a.replay_sample:
                    continue
                replay_seen += 1
            msgs = r["messages"]
            if msgs[-1]["role"] != "assistant" or any(m.get("tool_calls") for m in msgs) or \
                    any(not isinstance(m.get("content"), str) for m in msgs):
                res["by_kind"].setdefault("skipped_tool_or_multiturn", 0)
                res["by_kind"]["skipped_tool_or_multiturn"] += 1
                continue
            effort = r.get("reasoning_effort")
            off = effort == "off"
            kw = {} if effort is None else {"reasoning_effort": effort}
            train = tok.apply_chat_template(msgs, chat_template=tpl, tokenize=False, **kw)
            prompt = [m for m in msgs[:-1]]
            ev = tok.apply_chat_template(as_parts(prompt), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=not off)
            last = msgs[-1]
            reasoning = last.get("reasoning") or last.get("reasoning_content") or ""
            chan = "" if off or not reasoning else "<|channel>thought\n" + reasoning + "\n<channel|>"
            expect = ev + chan + last["content"].strip() + "<turn|>\n"
            kind = ("pair_off" if off else "pair_on") if is_pair else "replay"
            k = res["by_kind"].setdefault(kind, {"checked": 0, "identical": 0})
            k["checked"] += 1
            res["checked"] += 1
            if train == expect:
                k["identical"] += 1
                res["identical"] += 1
            elif len(res["first_failures"]) < 5:
                i = next((j for j, (x, y) in enumerate(zip(train, expect)) if x != y), min(len(train), len(expect)))
                res["first_failures"].append({"id": r["id"], "pos": i, "train": train[max(0, i - 80):i + 80],
                                              "expect": expect[max(0, i - 80):i + 80]})
            if not is_pair:
                o = tok.apply_chat_template(msgs, chat_template=old, tokenize=False, **kw)
                if o == train:
                    old_same += 1
                elif o.replace("<turn|>", " <turn|>", 1) == train:
                    old_space_only += 1
                else:
                    old_other += 1
            if is_pair and res["by_kind"][kind]["checked"] == 1:
                res[f"example_{kind}"] = {"id": r["id"], "eval_prompt_tail": ev[-160:],
                                          "train_head": train[:300], "train_tail": train[-200:]}
    res["replay_old_vs_new"] = {"same": old_same, "differ_by_system_space_only": old_space_only,
                                "other": old_other}
    res["template_sha256"] = hashlib.sha256(tpl.encode()).hexdigest()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
