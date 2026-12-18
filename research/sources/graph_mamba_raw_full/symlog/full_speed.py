"""Wall time for full 2400-update blocks, including transitions and concurrent validation."""
from pathlib import Path
import json,statistics,time
root=Path(__file__).resolve().parent/'full'
def report():
    rows=[json.loads(line) for line in (root/'train.jsonl').read_text().splitlines() if line.strip()]
    seq={r['step']:r for r in rows}
    assert list(seq)==sorted(set(seq)) and len(rows)==len(seq)
    k=rows[-1]['step']
    blocks=[]
    for j in range(10200,k-2399,2400):
        vals=[seq[t] for t in range(j+100,j+2401,100)]
        stage='original' if j<24600 else 'static' if j<41400 else 'reuse'
        sec=seq[j+2400]['timestamp']-seq[j]['timestamp']
        blocks.append(dict(first=j+1,last=j+2400,scene=vals[-1]['source'],stage=stage,wall=sec,sps=2400/sec,
            replay=2300/sum(100/t['steps_per_s'] for t in vals[1:]),accepted=statistics.mean(t['accepted'] for t in vals)))
    scenes=set(r['source'] for r in rows)
    current=[q for q in blocks if q['stage']=='reuse']
    seen=set(q['scene'] for q in current)
    z=dict(step=k,covered=len(seen),total=len(scenes),sps=None,eta_s=None,blocks=blocks)
    if seen==scenes:
        speed=2400*len(seen)/sum(statistics.mean(q['wall'] for q in current if q['scene']==scene) for scene in seen)
        z.update(sps=speed,eta_s=(500000-k)/speed)
    return z
if __name__=='__main__':
    z=report()
    for x in z['blocks'][-12:]:print(x['last'],x['scene'],x['stage'],round(x['sps'],1),round(x['replay'],1))
    print(z['step'],z['covered'],z['total'],z['sps'],z['eta_s'])
