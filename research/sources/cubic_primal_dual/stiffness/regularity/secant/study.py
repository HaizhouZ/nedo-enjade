import numpy as np, pandas as pd
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
A=4532028.0
width=1e-4
def law(p,l,q,w,a):
 if a:
  r=np.sqrt(1+4*a*q*np.maximum(0,p+q*l))
  return w*a*(2*np.maximum(0,p+q*l)/(1+r))**2, w*4*a*np.maximum(0,p+q*l)/(r*(1+r)), w*2*a/r**3, (p+q*l)<=0
 c=q*100; s=np.minimum(width,q*l);g=s-p;y=c*l
 r=np.hypot(g,y)
 assert (r>0).all()
 v=1-g/r;b=c*(1-y/r);phi=r-g-y
 d=1.01*b+q*v*v
 hard=phi-d*(width/q-l)-v*(width-s)>=0
 h=np.where(hard,s-width,s-q*l)
 den=d+np.where(hard,0,q*v)
 R=(phi+v*h)/den
 vp=y*y/r**3;bp=-c*y*g/r**3
 dp=1.01*bp+q*(2*v+(~hard))*vp
 grad=(v+vp*h-dp*R)/den
 vpp=3*vp*g/(r*r);bpp=c*y*(y*y-2*g*g)/r**5
 dpp=1.01*bpp+q*((2*v+(~hard))*vpp+2*vp*vp)
 dk=(vp+vpp*h-dpp*R-2*dp*grad)/den
 dk=np.where(l==0,0,dk)
 return w*(l+R),w*grad,w*dk,hard
def length(x):return np.sqrt(np.sum(x*x))
def rms(x):return length(x)/np.sqrt(len(x))
def symmetric(x,y):
 return abs(x-y)/np.maximum(1.e-24,abs(x)+abs(y))
def sec(f0,f1,f2,u,v):
 a=(f1-f0)/u;b=(f2-f1)/v
 return dict(rel=length((a-b)*v)/length(b*v),sym=np.median(symmetric(a,b)),err=rms((a-b)*v),df=rms(b*v),flip=(a*b<0).mean())
out=[];check=[]
for source in ['fb','sphere']:
 for frame in range(615,1200,20):
  with np.load(f'{source}{frame}.npz') as s:
   seq=[(s[f'key{i}'],s[f'z{i}']) for i in range(16)]
  for j in [5,10,12,13,14,15]:
   prev,mid,nxt=seq[j-2:j+1]
   both,idx,ia=np.intersect1d(mid[0],prev[0],assume_unique=True,return_indices=True)
   _,ib,ic=np.intersect1d(both,nxt[0],assume_unique=True,return_indices=True)
   raw=np.stack([prev[1][ia[ib]],mid[1][idx[ib]],nxt[1][ic]]).astype(float)
   mask=(raw[:,:,1].min(0)>1.e-7)&(raw[:,:,3].min(0)>0)&(raw[:,:,4].min(0)>0)
   z=raw[:,mask,:]
   t,p,l,q,w,force,kn,damp,ns=z.transpose(2,0,1)
   u=p[1]-p[0];v=p[2]-p[1]
   ref=(l[1],q[1],w[1])
   f,k,dk,h=law(p[1],*ref,0)
   keep=np.ones_like(h)
   for g in np.linspace(0,1,33):
    m=p.min(0)+g*np.ptp(p,axis=0)
    keep&=(law(m,*ref,0)[3]==h)
   keep&=(law(p,l,q,w,0)[3]==h).all(0)
   for name,a in [('fb',0),('sphere',A)]:
    fixed,K,Kp,_=law(p,*ref,a)
    mov=law(p,l,q,w,a)[0]
    onlyL=law(p,l,q[1],w[1],a)[0]
    onlyQ=law(p,l[1],q,w,a)[0]
    eps=1.e-11
    fd=(law(p[1]+eps,*ref,a)[1]-law(p[1]-eps,*ref,a)[1])/(2*eps)
    check.append([source,frame,j,name,length((fd-Kp[1])[keep])/max(1.,length(Kp[1][keep])),
        length((mov-force)[:,keep])/length(force[:,keep]) if source==name else np.nan])
    for cut in [.2,.5,1.,2.]:
     for region in (['all','ball'] if cut==.5 else ['all']):
      b=keep&(abs(u)>cut*1e-6)&(abs(v)>cut*1e-6)
      if region=='ball':b&=t[1]>0
      if b.sum()<6:continue
      k=K[1,b];d=Kp[1,b];y=v[b]
      rec=dict(source=source,frame=frame,j=j,name=name,cut=cut,region=region,n=b.sum(),eligible=len(b),
          k_rms=rms(k),kp_rms=rms(d),k_abs=np.median(abs(k)),kp_abs=np.median(abs(d)),
          norm_rate=length(d)/length(k)*1.e-6,rel_rate=np.median(abs(d)/np.maximum(abs(k),1.e-24))*1.e-6,
          drift=length(K[2,b]-k)/length(k),sym_drift=np.median(symmetric(K[2,b],k)),step=np.median(abs(y))*1e6,
          kneg=(k<0).mean())
      for mode,F in [('fixed',fixed),('moving',mov),('onlyL',onlyL),('onlyQ',onlyQ),('native',force)]:
       if mode=='native' and name!=source:continue
       for key,val in sec(*F[:,b],u[b],y).items():rec[mode+'_'+key]=val
      out.append(rec)
print('complete')
r=pd.DataFrame(out)
r.to_csv('frames.csv',index=False)
pd.DataFrame(check,columns=['src','frame','step','law','fd','rebuild']).to_csv('checks.csv',index=False)
z=r.query('cut==0.5 and region=="all"').groupby(['source','j','name']).median(numeric_only=True)
z.to_csv('summary.csv')
print(z.xs(15,level='j').round(5).T.to_string())
