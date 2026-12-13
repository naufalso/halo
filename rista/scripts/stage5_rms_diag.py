import json,collections,sys
f="outputs/stage5/open_models/runs/cmp1_gptoss120b/t1/predictions_seed42.jsonl"
c=collections.Counter();ex={};n=0;ct=[]
for ln in open(f):
    r=json.loads(ln)
    if r["task"]!="athenabench_rms": continue
    n+=1
    if not r["parse_failed"]: continue
    comp=(r.get("completion") or "");rs=r.get("reasoning")
    k=("length" if r.get("finish_reason")=="length" else "empty" if not comp.strip() else "reasoning_none" if rs is None and comp.strip() else "other_text")
    c[k]+=1; ct.append((r.get("usage") or {}).get("completion_tokens",0))
    ex.setdefault(k,[]).append((r["id"],r.get("finish_reason"),(r.get("details") or {}).get("error"),comp[:200].replace("\n"," "),(rs or "")[:120].replace("\n"," ")))
print(n,dict(c),"max/median tokens",max(ct),sorted(ct)[len(ct)//2])
for k,v in ex.items():
    for e in v[:2]: print(k,e)
