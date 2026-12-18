from pathlib import Path
import csv,numpy as np
sources={'SOC500k':'eval/fbsoc_settled','Secant210k':'../fb_multisecant/eval/210k/fbmultisecant_settled','PCG5x8':'rollout/PCG5x8_settled'}
data={k:np.load(v+'.npz') for k,v in sources.items()}
end=min(1200,min(len(d['stats'])-int(str(d['error'])!='null') for d in data.values()))
with open('eval/prefix.csv','w') as f:
 w=csv.writer(f);w.writerow(['method','frame','load_N','slip_mps','max_W','gap_W'])
 for name,d in data.items():
  m=d['metrics'][600:end,-1,0].astype(float)
  for i,row in enumerate(m):
   w.writerow([name,601+i,row[1],row[5]/row[1],.6*row[5],.6*row[5]+row[9]])
  s=m.sum(0)
  print(name,end,'avg load, last load, weighted slip, gap %',s[1]/len(m),m[-1,1],s[5]/s[1],100*(1+s[9]/(.6*s[5])))
