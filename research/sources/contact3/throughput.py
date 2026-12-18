import json,collections,statistics
from pathlib import Path
def read(prefix):
 return [json.loads(line) for line in Path(prefix,'train500/train.jsonl').read_text().splitlines() if line.endswith('}')]
a=read('../schur_unit');b=read('.')
end=min(10000,b[-1]['step'])
def report(r):
 print(r[-1]['step'],round(r[-1]['step']/r[-1]['seconds'],2), 'bp',round(statistics.mean(x['backprop_fraction'] for x in r),5),'peak',max(x['memory_gib'] for x in r))
def hot(r):
 d=collections.defaultdict(list)
 for i,j in zip(r,r[1:]):
  dt=j['seconds']-i['seconds']
  if i['source']==j['source'] and dt>0 and j['step']-i['step']==100:d[j['source']].append(dt)
 return d
for z in [a,b]:report([x for x in z if x['step']<=end])
report(b)
x,y=hot([r for r in a if 24000<=r['step']<=133400]),hot(b)
for k in sorted(x.keys()&y.keys()):
 print(k,len(x[k]),len(y[k]),round(100/statistics.median(x[k]),1),round(100/statistics.median(y[k]),1))
print('config match',json.load(open('../schur_unit/train500/protocol.json'))['upstream']==json.load(open('train500/protocol.json'))['upstream'])
