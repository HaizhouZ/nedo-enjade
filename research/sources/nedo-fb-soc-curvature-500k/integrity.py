from pathlib import Path
from monitor import old,new,records
import json,torch,math
p,q=[json.loads((path/'protocol.json').read_text()) for path in [new,old]]
assert p.pop('objective')!=q.pop('objective') and p==q
def get(d,n):return torch.load(d/n,map_location='cpu',weights_only=True)
def scan(v):
 if isinstance(v,torch.Tensor):
  assert torch.isfinite(v).all()
  return v.numel()
 if isinstance(v,(tuple,list)):return sum(map(scan,v))
 if isinstance(v,dict):return scan(list(v.values()))
 if isinstance(v,float):assert math.isfinite(v)
 return 0
a,b=[get(folder,'initial.pt')['network'] for folder in (new,old)]
assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
ck=get(new,'checkpoint.pt')
stats={'matching_protocol_except_objective':True,'matching_init_tensors':len(a),'last_saved':ck['step'],'optimizer_tensors_elements':scan(ck['optimizers']),'network_elements':scan(ck['network'])}
for step in range(10000,ck['step']+1,10000):
 x=get(new,f'weights_{step:06}.pt')
 assert x['iteration']==step and x['objective']==ck['objective'] and scan(x['network'])==stats['network_elements']
assert all(torch.equal(ck['network'][k],x['network'][k]) for k in a)
rows=records(new)
assert len({v['step'] for v in rows})==len(rows)
scan(rows)
stats.update(last_log=rows[-1]['step'],log_count=len(rows),nonfinite_update_messages=Path('console.log').read_text().count('nonfinite update'))
if ck['step']==500000:
 stats['wall_s']=round((new/'weights_500000.pt').stat().st_mtime-(new/'initial.pt').stat().st_mtime,2)
 stats['steps_per_s']=round(500000/stats['wall_s'],2)
print(stats)
Path('integrity.json').write_text(json.dumps(stats,indent=2))
