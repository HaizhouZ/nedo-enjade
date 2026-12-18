import statistics as s, json,sys,ast
from pathlib import Path
for p in sys.argv[1:]:
 a=json.load(open(p+'/panel.json'))
 d={k:{(r['src'],r['path'],r['frame']):r['curve'] for r in a if r['model']==k} for k in ['frozen','tail']}
 assert d['frozen'].keys()==d['tail'].keys()
 for j in [1,51,101,151]:
  x,y=([s.median(v[i][j:j+50]) for i in d['frozen']] for v in d.values())
  print(p,j,s.median(x),s.median(y),sum(b<a for a,b in zip(x,y)),s.median(b/a for a,b in zip(x,y)))
 for k in d:
  print(k,[round(s.median(v[151:]),6) for i,v in d[k].items() if i[0]=='human_vto'])
 f=Path(p+'.log')
 if f.exists():
  arr=[row for l in f.read_text().splitlines() if l.startswith('TRIAL_BIND') for row in ast.literal_eval(l[l.index('[['):])]
  print(len(arr),sum(x[0] for x in arr),max(x[1] for x in arr),sum(x[2] for x in arr))
