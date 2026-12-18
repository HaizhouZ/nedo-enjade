"""Compare recorded wall times. No changes to the process or sample distribution."""
from collections import Counter,defaultdict
from pathlib import Path
import json,csv,statistics,os
here=Path(__file__).resolve().parent
os.chdir(here.parent)
def load(path):
 return [json.loads(l) for l in Path(path).open() if l.endswith('\n')]
old=load('nedo-fb-official-scale-500k/metrics.jsonl')
oldcnt=Counter()
for r in old:oldcnt[r['source']]+=r['train/updated']
assert sum(oldcnt.values())==500000
print('weighted',old[-1]['progress/elapsed_s']/60,oldcnt)
data={}
for key,path in [('native','official_fb/train'),('kkt','nedo-fb-kkt-soc-official-norm-local-500k/run'),('natural','nedo-fb-natural-schur-soc-500k/run'),('adaptive',here/'run')]:
 d=Path(path);a=load(d/'train.jsonl');valid={}
 if key!='native':
  for f in d.glob('val_*.json'):
   j=int(f.stem[4:])
   if j!=10000 and j%50000:continue
   sec=f.stat().st_mtime-(d/f'weights_{j:06d}.pt').stat().st_mtime
   if sec>=0:valid[j]=sec
 base=0;last=0;rows=[]
 for i,r in enumerate(a):
  j=r['step'];n=j-last
  dt=r['seconds']-base if 'seconds' in r else n/r['steps_per_s']
  base+=dt
  assert dt>0 and 0<n<=100
  rotated=last==0 or (last<=10200 and last%600==0) or (last>=10200 and (last-10200)%2400==0)
  val=valid.get(last,0.)
  if dt<val:val=0.
  # Native records the sampler label *after* the boundary change.
  src=a[i-1]['source'] if key=='native' and i else r['source']
  if key=='native':
   rotated=j%600==0 if j<=10200 else (j-10200)%2400==0
  rows.append(dict(start=last,end=j,source=src,n=n,dt=dt,rotate=rotated,val=val))
  last=j
 data[key]=rows
def tab(key,end,low):
 bysource=defaultdict(lambda:[0,0.,0.,0.,0])
 for r in data[key]:
  if not low<r['end']<=end:continue
  v=bysource[r['source']]
  v[0]+=r['n'];v[1]+=r['dt'];v[2]+=r['val']
  if r['rotate']:v[3]+=r['dt']-r['val'];v[4]+=r['n']
 return bysource
def summarize(x):
 steps,seconds,valid,pool_first,wn=map(sum,zip(*x.values()))
 print(steps,'min %.2f; val %.2f; all first windows %.2f; rate %.1f'%(seconds/60,valid/60,pool_first/60,steps/seconds))
 for label,keys in [('human_layered',{'human_layered'}),('human_other',{'human_single','human_vto'}),('others',{k for k in x if not k.startswith('human')})]:
  n,s,v,t,w=map(sum,zip(*(x[k] for k in keys)))
  print(label,n,'%.1f s %.2f min %.2f%% rate %.1f regular rate %.1f'%(s,s/60,100*s/seconds,n/s,(n-w)/(s-t-v)))
out=[]
for name in data:
 x=tab(name,500000,0)
 print(name);summarize(x)
 if len(x)==11:print('reweight_27 min',sum(oldcnt[k]*(s-v)/n for k,(n,s,v,z,w) in x.items())/60)
 for k,(n,s,v,z,w) in x.items():
  out.append(dict(job=name,family=k,steps=n,minutes=s/60,updates_s=n/s,regular_updates_s=(n-w)/(s-v-z) if n>w else None,validation_s=v,first_windows_s=z,old_weighted_count=oldcnt[k]))
for name in ('native','natural','adaptive'):
 print(name,'10000:50000');summarize(tab(name,50000,10000))
print('source agreement',[(k,sum(a['source']==b['source'] for a,b in zip(data['natural'],v)),len(v)) for k,v in data.items()])
with (here/'timing.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
