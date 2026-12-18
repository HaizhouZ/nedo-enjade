import pandas as pd
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
frames=[]
for part in ('core','outer'):
 x=pd.read_csv(part+'_MB.csv')
 x['DRAM_MB']=x.DR+x.DW
 x['DRAM_peak_pct']=pd.read_csv(part+'.csv')['dram__throughput.avg.pct_of_peak_sustained_elapsed']
 x=x.groupby('method',sort=False)[['DRAM_MB','L2','hit','L2pct','DRAM_peak_pct']].median()
 frames.append(x)
pd.concat(frames).to_csv('summary.csv')
d=pd.read_csv('ablation.csv')
assert len(d)==360 and d.all_equal.all()
e=pd.read_csv('outer_keyed.csv').drop_duplicates(['frame','K'],keep='last')
assert len(e)==120
print(e[['trial_diff_um','max_history_diff','max_dual_diff']].max())
e.to_csv('outer_timing.csv',index=False)
r=d.pivot(index=['frame','K'],columns='variant',values='ms')
v=e.set_index(['frame','K']).join(r)
v['core_gain']=v.original/v.fixed
v['outer_gain']=v.standard_ms/v.masked_ms
print(v.groupby('K').median().round(4).to_string())
v.groupby('K').median().to_csv('time_summary.csv')
