import numpy as np,pandas as pd
from pathlib import Path
exec(Path('analyze.py').read_text().split('rows=[]')[0])
def cubic(p,old,q,w,a):
 u=p+q*old
 r=np.sqrt(1+4*a*q*np.maximum(u,0))
 return w*a*(2*np.maximum(u,0)/(1+r))**2,w*(1-1/r)/q,u<=0
out=[]
for path in sorted(Path('.').glob('packet*_15.npy')):
 frame=int(path.stem[6:].split('_')[0])
 t,p,old,q,w,fn,kn,damp,ns,dp,df,dt=np.load(path).astype('d').T
 f,k,h,_=response(p,old,q,w)
 on=(old==0)&(p<=0)
 keep=np.ones_like(on)
 eps=1.e-11
 side=[response(p+v*eps,old,q,w) for v in [-1,1]]
 derivative=(side[1][0]-side[0][0])/(2*eps)
 mask=(side[1][2]==side[0][2])&(abs(p)>eps)
 assert norm((k-derivative)[mask])/norm(k[mask])<1.e-5
 for s in np.linspace(0,1,129):
  u=p+dp*s
  z,v,m,_=response(u,old,q,w)
  keep&=(m==h)&(((old==0)&(u<=0))==on)
 # Compare laws on the intersection of positive, non-switching contacts.
 active=keep&(p>0)&(p+dp>0)
 for name,a in [('fb',0),('cubic',5e5),('sphere',4532028),('cloth',9318470)]:
  if a:
   F,K,_=cubic(p,old,q,w,a)
   G,L,_=cubic(p+dp,old,q,w,a)
  else:F,K,G,L=f,k,z,v
  for region,b in [('all',active),('sphere',active&(t==1))]:
   A=(G-F)[b];B=(K*dp)[b]
   # relative best scalar linear fit error after allowing arbitrary gain
   scalar=dot(A,B)/dot(B,B)
   out.append(dict(name=name,region=region,frame=frame,n=b.sum(),lin_error=norm(A-B)/norm(A),best_gain=scalar,fit_error=norm(A-scalar*B)/norm(A),df_rms=norm(A)/np.sqrt(len(A)),err_rms=norm(A-B)/np.sqrt(len(A)),slope=norm(B)/norm(dp[b]),switch_share=dot((z-f)[~keep],(z-f)[~keep])/dot(z-f,z-f)))
r=pd.DataFrame(out)
r.to_csv('matched_active.csv',index=False)
print(r.groupby(['name','region']).median().round(5).to_string())
print('max diff',np.max(abs(r.query("name=='fb' and region=='all'").sort_values('frame').switch_share.values-pd.read_csv('response.csv').query("group=='all' and scale==1 and j==15").sort_values('frame').cross_share.values)))
