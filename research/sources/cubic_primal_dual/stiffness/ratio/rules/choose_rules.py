from rank import *
a=pd.concat([measure('val'),measure('refine')],ignore_index=True)
sel={}
for t in ('fb','prox'):
 b=a[a.tag==t].sort_values('rank',ascending=False)
 assert len(list(Path('roll').glob(f'refine_{t}_*.csv')))==18
 fn=b[b.name.str.startswith(('free','ctrl'))]
 final=b.iloc[0]['name'];noTime=fn.iloc[0]['name']
 sel[t]=list(dict.fromkeys([final,noTime,'free5b85']))
 if len(sel[t])<3:sel[t].append(b[b.name.str.contains('1x6')].iloc[0]['name'])
 print(t,sel[t])
 spec=json.loads(Path(f'models/{t}_second.json').read_text())[noTime]
 assert len(spec['weight'])==1
 Path(f'models/{t}_rule.json').write_text(json.dumps({k:spec[k] for k in ['terms','weight','controller']},indent=2))
Path('selection.json').write_text(json.dumps(sel))
