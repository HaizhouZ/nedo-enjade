import json, math, statistics, torch, os
from collections import defaultdict
from pathlib import Path
from training.ema_plateau import adjust, DECAY
root=Path.cwd()
def save(data,p):
    tmp=p.with_suffix('.pending')
    torch.save(data,tmp)
    tmp.replace(p)

ck=root/'checkpoint.pt'
s=torch.load(ck,map_location='cpu',weights_only=False)
step=s['step']
p=root/'fixed47'/str(step)
rows=list(map(json.loads,(p/'replay.jsonl').open()))
control=s.get('controller',dict(lr=1e-4,ema_start=step,decay=DECAY,last_eval=-1))
if control['last_eval']==step:
    print('already scored',step)
    quit()
assert control['last_eval']<step
group=defaultdict(lambda:defaultdict(list))
for r in rows:
    group[r['model']][r['index']].append(r)
assert 'raw' in group and ('ema' in group)==('ema' in s)
summary={}
for name,frames in group.items():
    assert set(frames)==set(range(47))
    good={}
    for idx,records in frames.items():
        assert sorted(r['rep'] for r in records)==[0,1,2]
        if all(r['valid'] and math.isfinite(r['final']) for r in records):
            good[idx]=statistics.median(r['final'] for r in records)
    if not good:raise RuntimeError('no successful fixed frames')
    metric=statistics.median(good.values())
    result=dict(valid=len(good),median=metric,step=int(name) if name.isdigit() else step,model='ema' if name=='ema' else 'raw')
    for kind in ['human_vto','layered4','moving_support_4_layers']:
        vals=[v for k,v in good.items() if frames[k][0]['source']==kind]
        if vals:result[kind]=statistics.median(vals)
    summary[name]=result
    prev=control.get('best')
    if prev is None or (-len(good),metric)<(-prev['valid'],prev['median']):
        control['best']=result
        best=s['ema'] if name=='ema' else (s if name=='raw' else torch.load(root/f'step-{name}.pt',map_location='cpu',weights_only=False))
        save(dict(step=result['step'],config=s['config'],network=best['network'],curvature_head=best['curvature_head'],fixed47=result),root/'best-inference.pt')
if 'ema' in group:
    scored=summary['ema']
    control=adjust(control,[scored['valid'],scored['median']])
else:
    control.update(reference=[summary['raw']['valid'],summary['raw']['median']],stale=0)
control.update(last_eval=step,next_eval=min(500000,step+s["config"]["validate_every"]))
logs={'fixed47/eval_step':step,'fixed47/next_lr':control['lr'],'fixed47/stale':control['stale'],
      'fixed47/best_step':control['best']['step'],'fixed47/best_median':control['best']['median'],
      'fixed47/best_ema':int(control['best']['model']=='ema')}
for name in ['raw','ema']:
    for k,v in summary.get(name,{}).items():
        if k not in ('step','model'):logs['fixed47/'+name+'_'+k]=v
control['logs']=logs
s['controller']=control
report=dict(step=step,results=summary,control=control)
(p/'scores.json').write_text(json.dumps(report,indent=2))
if not (root/f'step-{step}.pt').exists():
    (root/f'step-{step}.pt').hardlink_to(ck)
save(s,ck)
if step==500000:
    row=json.loads((root/'fixed47/final-row.json').read_text())
    with (root/'metrics.jsonl').open('a') as f:print(json.dumps(dict(row,**logs)),file=f)
print(json.dumps(report),flush=True)
