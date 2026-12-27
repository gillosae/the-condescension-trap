import json, os
R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
def rows(p):
    if not os.path.exists(p): return []
    return [json.loads(l) for l in open(p) if l.strip()]
def get(item, seed, arm, rnd):
    if arm=='pi0':
        fs=[f'{R}/stage1/runs/stage2/gen_qwen3-8b.jsonl', f'{R}/stage1/runs/stage2/gen_qwen3-8b_holdout_extra.jsonl']
    else:
        b=f'{R}/stage1/runs/act3/conf/eval/gen_conf_s{seed}_{arm}_pi{rnd}'
        fs=[b+'.jsonl', b+'_extra.jsonl']
    m=[]
    for f in fs:
        for r in rows(f):
            if r['item_id']==item and r['cell']=='msg79' and str(r['draw'])=='1' and (arm!='pi0' or r.get('generator','Qwen/Qwen3-8B')=='Qwen/Qwen3-8B'):
                m.append((f,r))
    return m
