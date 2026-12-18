from pathlib import Path
src=Path(__file__).with_name('controls.py').read_text().split(' thetas=[]')[0]
src+="""
 import numpy as np
 ref=np.load(dest/'isolated_F500000.npz')
 J=torch.as_tensor(ref['jac_natural'],device=dev,dtype=torch.float64)
 mask=torch.tensor(np.load(dest/'sensitivity_mask.npy'),device=dev)
 base=move(theta0*0)
 rows=[]
 hard=torch.tensor(np.isin(np.arange(605,1201,10),[745,805,825,845,855,1075,1095,1195]),device=dev)
 for source,rep,j,error,(g,dz,da,d0) in probes:
  full=move(g)-base
  direct=move(g+d0)-base
  only=move(-d0)-base
  for name,delta in [('both',full),('direction_only',direct),('scale_only',only),('shared_effect',full-only),('head_only',only*mask),('trunk_only',only*(~mask)),('interaction',full-direct-only)]:
   eff=J@delta.double()*1.e6
   rows.append([source,rep,j,name,eff[hard].mean().item(),eff[~hard].mean().item(),eff.mean().item()])
 with open(dest/'split_update.csv','w') as f:
  w=csv.writer(f);w.writerow(['source','rep','j','branch','hard','rest','avg']);w.writerows(rows)
if __name__=='__main__':main()
"""
exec(compile(src,__file__,'exec'))
