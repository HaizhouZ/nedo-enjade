import numpy as np, pandas as pd
from pathlib import Path
d=Path(__file__).resolve().parent
data=[];sets=[]
def calc(V):
 K,p,L,C,E,A,ns,eta,fn,hi=V.T
 assert (eta==0).all() and (A==1).all()
 rho=inv*C
 shift=np.minimum(w,rho*L)
 g=shift-p
 v=C*L
 r=np.hypot(g,v)
 with np.errstate(all='ignore'):
  a=1-g/r; b=C*(1-v/r)
  a=np.where(r==0,0,a);b=np.where(r==0,C,b)
  den=(1+inv)*b+inv*C*a**2
  phi=r-g-v
  soft=(phi-den*(w/rho-L)-a*(w-shift))<0
  est=E*A*a/(den+soft*a*rho)
  t=np.abs(g)/np.maximum(v,1e-30)
  return dict(K=K,p=p,L=L,C=C,E=E,g=g,v=v,t=t,est=est,a=a,b=b,soft=soft)
def rms(x):return np.sqrt((x**2).mean())
for f in range(605,1200,10):
 z=np.load(d/f'fbtrace/{f}.npz')
 w,inv=float(z['width']),float(z['inv']);v={}
 for j in [0,1,3,5,10,15,30,50]:
  y=z['v'+str(j)].astype('d');keys=z['key'+str(j)]
  act=y[:,0]>1e-4
  y=y[act];keys=keys[act]
  assert len(np.unique(keys))==len(keys)
  q=calc(y);v[j]=(keys,q,y)
  K=q['K'];wgt=K**2/(K**2).sum()
  data.append(dict(frame=f,j=j,active=len(y),K=rms(K),matched_err=rms(q['est']-K)/rms(K),soft=q['soft'].mean(),hardK2=wgt[~q['soft']].sum(),near=(q['t']<.1).mean(),nearK2=wgt[q['t']<.1].sum(),gap=np.median(abs(q['g']))*1e6,scaled=np.median(q['v'])*1e6,nonzero=(q['L']>0).mean(),invC=np.median(1/q['C']),ep=q['E'].mean(),medKC=np.median(K*q['C'])))
 for l,h in [(1,15),(5,15),(5,50),(15,50)]:
  a,b=v[l],v[h]
  common,i,k=np.intersect1d(a[0],b[0],return_indices=True,assume_unique=True)
  x,y=a[2][i],b[2][k]
  x0,y0=calc(x),calc(y)
  X,Y=x[:,0],y[:,0]
  cf=y.copy();cf[:,3:6]=x[:,3:6]
  sets.append(dict(frame=f,l=l,h=h,common=len(x),share_l=len(x)/len(a[0]),share_h=len(x)/len(b[0]),K_l=rms(X),K_h=rms(Y),grow=np.mean(Y>X),K_keepC=rms(calc(cf)['est']),C_l=np.median(1/x[:,3]),C_h=np.median(1/y[:,3]),gap_l=np.median(abs(x0['g']))*1e6,gap_h=np.median(abs(y0['g']))*1e6,u_l=np.median(x0['v'])*1e6,u_h=np.median(y0['v'])*1e6,near_l=(x0['t']<.1).mean(),near_h=(y0['t']<.1).mean(),softboth=(x0['soft']&y0['soft']).mean(),weighted_gains=(sum(Y**2)-sum(X**2))/(sum(b[1]['K']**2)-sum(a[1]['K']**2))))
a,b=pd.DataFrame(data),pd.DataFrame(sets)
a.to_csv(d/'fbwhy.csv',index=False);b.to_csv(d/'fbmatched.csv',index=False)
print(a.drop(columns='frame').groupby('j').median().round(4).to_string())
print(b.drop(columns='frame').groupby(['l','h']).median().round(4).to_string())
print(a.matched_err.quantile([.5,.9,.95,.99,1]))
