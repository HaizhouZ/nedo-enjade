import json,sys,collections,numpy as np
from pathlib import Path
root=Path(sys.argv[1])
d={};c=collections.Counter();prev=0
for line in open(root/'metrics.jsonl'):
 r=json.loads(line)
 if 'train/batch_size' in r:d[r['step']]=(r['source'],r['train/batch_size'])
for k,(s,b) in sorted(d.items()):c[s]+=k-prev;prev=k
sizes={}; freq=collections.Counter()
for l in open(root/'proposals.jsonl'):
 a=json.loads(l)
 if a.get('archive') and a['accepted'] and a['clip'].startswith('layered/'):
  p=a['archive']
  if p not in sizes:
   with np.load(p) as z:sizes[p]=int((~z['pinned'].astype(bool)).sum())
  freq[sizes[p]]+=1
print(c,freq)
groups={0:['moving_obstacle','moving_support_2_layers','moving_support_3_layers','layered3','obstacle'],9:['moving_support_4_layers','layered4'],12:['human_vto'],47:['human_single'],48:['human_layered']}
counts={i:sum(c[s] for s in sources) for i,sources in groups.items()}
f=sum(v for n,v in freq.items() if n>1500)/sum(freq.values())
counts[4]=round(c['layered']*f);counts[0]+=c['layered']-counts[4]
assert sum(counts.values())==500000
print(counts)
for nl in [False,True]:
 times={a['case']:a['ms'] for p in ('cpu_capacity.jsonl','cpu_human.jsonl') for a in map(json.loads,open(p)) if a['nonlinear']==nl}
 if times.keys()!=counts.keys():continue
 ms=sum(v*times[k] for k,v in counts.items())/500000
 print(nl,'ms,ups,hours',ms,1000/ms,ms/7.2,'hours by case',{i:round(times[i]*n/3.6e6,3) for i,n in counts.items()})
 print('extra ms,full hrs',[(x,round((ms+x)/7.2,2)) for x in (10,25,50,100,200)])
