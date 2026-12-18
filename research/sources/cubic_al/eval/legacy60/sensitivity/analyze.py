from pathlib import Path
import numpy as np, pandas as pd
root=Path(__file__).resolve().parent
exec((root.parent/'fbwhy.py').read_text().split('for f in range(605')[0])
rec=[]
for name,folder in [('fb',root/'native'),('embed',root.parent/'fbtrace15')]:
 for f in sorted(folder.glob('*.npz')):
  z=np.load(f); inv,w=float(z['inv']),float(z['width'])
  for j in range(1,16):
   rows=z['v'+str(j)].astype('d')
   keys=z['key'+str(j)]
   q=calc(rows)
   if j>1:
    _,i,h=np.intersect1d(oldkeys,keys,return_indices=True,assume_unique=True)
    focus=(old['L'][i]>1e-6)&(old['t'][i]<=.1)&(old['E'][i]==1)&old['soft'][i]&(old['K'][i]>1e-4)
    i=i[focus];h=h[focus]
    if len(i):
     r=oldrows[i];r=r.copy()
     orig=calc(r)
     lv=orig['v']
     def test(delta):
      trial=r.copy()
      trial[:,1]-=delta
      return calc(trial)['est']
     rel=np.maximum(abs(test(1e-6)-orig['est']),abs(test(-1e-6)-orig['est']))/orig['est']
     delta=abs(q['K'][h]-old['K'][i])/old['K'][i]
     inbranch=q['soft'][h]&(q['L'][h]>1e-6)&(q['E'][h]==1)&(q['K'][h]>1.e-4)
     center=r.copy();center[:,1]=np.minimum(lv*inv,w)
     dh=lv*1.e-6;plus=center.copy();minus=center.copy()
     plus[:,1]-=dh;minus[:,1]+=dh
     num=(calc(plus)['est']-calc(minus)['est'])/(2*dh)
     exact=1/(4*inv*lv*orig['C'])
     ok=calc(plus)['soft']&calc(minus)['soft']
     num[~ok]=np.nan
     rec.append(pd.DataFrame(dict(model=name,frame=int(f.stem),step=j,L=orig['L']*1000,v=lv*1e6,relative=rel,delta=delta,same=inbranch,err=abs(num/exact-1),K=orig['K'],KC=orig['K']*orig['C'],Kerr=abs(orig['K']-orig['est'])/orig['K'])))
   old=q;oldkeys=keys;oldrows=rows
t=pd.concat(rec,ignore_index=True)
t['band']=pd.cut(t.L,bins=[0,1,5,20,100000])
t['jump']=t.delta>.5
t['finite']=t.relative>.5
print('fd',t.err.max(),'ok',t.err.notna().sum(),'outside compliant',t.err.isna().sum(),'replay',t.Kerr.quantile([.5,.95,.99]).values)
for label,r in [('all',t),('same',t[t.same])]:
 a=r.groupby(['model','band'],observed=True).agg(n=('L','size'),K=('K','median'),KC=('KC','median'),v=('v','median'),relative=('relative','median'),delta=('delta','median'),jump=('jump','mean'),finite=('finite','mean'))
 print(label,a.round(4).to_string());a.to_csv(root/f'sensitivity_{label}.csv')
print('per frame')
b=t.groupby(['model','band','frame'],observed=True).agg(real=('jump','mean'),relative=('relative','median'),delta=('delta','median'),n=('L','size'))
print(b.groupby(['model','band'],observed=True).median().round(4).to_string());b.to_csv(root/'sensitivity_frames.csv')
