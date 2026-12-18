from pathlib import Path
import numpy as np,json,csv
def record(j,rep,arm=''):
 suffix='_'+arm+str(rep) if arm else ('' if rep==1 else f'_r{rep}')
 f=Path('eval')/(f'{j}_500000_spin0_1800{suffix}.json')
 if f.exists():return json.loads(f.read_text())
 return {}
if __name__=='__main__':
 with open('order.csv','w') as f:
  out=csv.writer(f)
  out.writerow(['model','initialization','repeat','last_frame','failed_frame','angle_deg','hold_end_deg'])
  for job,arm in [('w96d1',''),('hard_w96d1',''),('hard_w96d1','margin'),('hard_w96d1','order')]:
   records=[record(job,i,arm) for i in range(1,6)]
   grid=[]
   for i,r in enumerate(records):
    if not r:continue
    out.writerow([job,arm or 'default',i+1,r['last'],r['failed_frame'],r.get('angle'),r.get('end_angle')])
    if not r['failed_frame']:grid.append(r['angle'])
   print(job,arm or 'default',len(grid),np.round(grid,2),'median',round(np.median(grid),2) if grid else None)
