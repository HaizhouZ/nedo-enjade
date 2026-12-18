import csv,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
sets=[('axis',root.parent/'graph_mamba_local/run/val_010000.json'),('row',root.parent/'graph_mamba_rows/run/val_020000.json'),('gain',root.parent/'graph_mamba_gain/run/val_030000.json')]+[('contract',p) for p in sorted((root/'run').glob('val_*.json'))]
keys={}
with (root/'holdout.csv').open('w') as f:
 out=csv.writer(f)
 out.writerow(['scale','step','window','family','valid','start_rms_N','final_rms_N','final_net_force_N','soc_J','merit_J'])
 for label,path in sets:
  d=json.loads(path.read_text())
  for window,field in enumerate(['records','warm_records']):
   starts={}
   vals=[]
   for x in d[field]:
    fam=x['family']
    if x.get('outer')==1:
     starts[fam]=x.get('force_rms_N')
     k=fam,window
     key=(Path(x['clip']).name,x['frame'],x.get('source_end'))
     assert key==keys.setdefault(k,key),(path,k,key,keys[k])
    if x.get('outer')==15 or not x.get('valid'):
     out.writerow([label,d['step'],window,fam,x.get('valid'),starts.get(fam),x.get('force_rms_N'),x.get('net_force_N'),x.get('soc_J'),x.get('merit')])
     if x.get('valid'):vals.append(x['force_rms_N'])
   if vals:print(label,d['step'],window,len(vals),round(statistics.median(vals),6),round(max(vals),5))
