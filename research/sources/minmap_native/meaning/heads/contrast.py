from pathlib import Path
import numpy as np,pandas as pd
out=Path(__file__).resolve().parent
rows=[]
for path in sorted(out.glob('jac_?500.npz')):
 z=np.load(path)
 y=z['jac'].reshape(60,15,256,2,3,3,3)[:,1:]
 obs=z['obs'].reshape(60,15,256,12)[:,1:]
 amp=np.linalg.norm(obs[...,3:6],axis=-1)
 for label,mask in [('all',amp>=0),('top10',amp>=np.quantile(amp,.9,axis=2,keepdims=True)),('middle',amp>=.1)]:
  for k,field in enumerate(['g','p','u']):
   a,b=y[mask][:,:,:,k,:].transpose(1,0,2,3)
   def norm(v):return np.sqrt((v*v).sum((-2,-1))/3)
   same=norm(a+b);flip=norm(a-b)
   trace=lambda x:x.trace(axis1=-1,axis2=-2)/3
   rows.append([path.stem[-4:],label,field,len(a),np.median(same),np.median(flip),np.median(same)/np.median(flip),np.mean(same>flip),np.median(trace(a)),np.median(trace(b)),np.mean(trace(b)>0),np.median(norm(b))])
w=pd.DataFrame(rows,columns='net subset field n same opposed ratio fraction_higher center near near_pos near_mag'.split())
w.to_csv(out/'contrast.csv',index=False)
print(w.query("subset!='middle' and field!='p'").round(3).to_string(index=False))
