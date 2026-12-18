from pathlib import Path
import statistics as st,json,math,time
r=list(map(json.loads,open('run/train.jsonl')))
a,b=r[-min(len(r),101)],r[-1]
s=(b['step']-a['step'])/max(b['seconds']-a['seconds'],1.e-9)
tail=r[-100:];loss=[x['loss'] for x in tail if x['loss'] is not None]
print('step',b['step'],'sps',round(s,2),'eta_min',round((500000-b['step'])/max(.1,s)/60,1),'accepted',round(st.mean(x['accepted'] for x in tail),3),'med',round(st.median(loss),5),'max',round(max(loss),3),'scale',round(b['contact_scale'],4),'age',round(time.time()-Path('run/train.jsonl').stat().st_mtime,2),'weights',len(list(Path('run').glob('weights*.pt'))))
