import numpy as np,json,csv
a=list(map(json.loads,open('eval/masked.jsonl')))
with open('eval/free.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','mode','garment','step','pins','initial_all','initial_free','r15_free','r30_free','late_all','late_free','late_pin_contrib','late_trial_free'])
 for x in a:
    z=np.array(x['series']);t=np.median(z[151:],axis=0)
    w.writerow([x['model'],x['mode'],x['garment'],x['step'],x['pins'],z[0,0],z[0,1],z[15,1],z[30,1],t[0],t[1],t[2],t[4]])
    if x['model']=='official08' and x['mode']=='overwrite':print(x['garment'],x['pins'],'%.4g %.4g %.4g %.4g'%(z[0,1],*t[:3]))
for k in dict.fromkeys((r['model'],r['mode']) for r in a):
 r=[v for v in a if (v['model'],v['mode'])==k];z=np.array([v['series'] for v in r]);t=np.median(z[:,151:],axis=1)
 print(k,len(r),np.median(z[:,[0,15,30],1],0),np.median(t,0),sum(t[:,2]**2>.9*t[:,0]**2))
