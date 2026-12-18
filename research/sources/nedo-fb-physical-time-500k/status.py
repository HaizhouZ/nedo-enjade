from pathlib import Path
import json,math,sys,statistics
p=Path(__file__).resolve().parent
for root in (p,p.parent/'nedo-fb-adaptive-warm-500k'):
    data=[json.loads(line) for line in (root/'run/train.jsonl').read_text().splitlines(keepends=True) if line.endswith('\n')]
    if root==p: end=min(int(sys.argv[1]) if len(sys.argv)>1 else data[-1]['step'], data[-1]['step'])
    data=[r for r in data if r['step']<=end]
    n=0;sec=0;bp=0;peak=0
    for r in data:
        steps=r['step']-n;n=r['step']
        sec+=steps/r['steps_per_s'];bp+=steps*r['backprop_fraction'];peak=max(peak,r['memory_gib'])
    print(root.name,'step',n,'avg/s',round(n/sec,2),'backprop %',round(bp*100/n,3),'peak logged GPU GiB',peak,'last',data[-1]['source'])
    print('max sampled merit',max(t['merit'] for t in data),'max sampled grad norm',max(t['grad_norm'] for t in data),'log p50 grad',statistics.median(t['grad_norm'] for t in data))
    if not (root/'run/val_010000.json').exists(): continue
    v=json.loads((root/'run/val_010000.json').read_text())
    print('10k',[(k,v.get(k)) for k in ['complete','warm_complete','warm_committed','median_force_rms_N','warm_median_force_rms_N']])
    for k in ('records','warm_records'):
        print(k,[(r['family'],round(r.get('force_rms_N',-1),6)) for r in v[k] if r.get('outer')==15 or not r.get('valid',True)])
