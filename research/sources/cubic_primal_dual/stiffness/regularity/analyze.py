"""Per-frame response at actual FB500 proposals. Local force is signed, before recovery."""
import numpy as np,pandas as pd
from pathlib import Path
width=1.e-4
def response(p,old,q,w):
 c=q*100
 s=np.minimum(width,q*old)
 g=s-p
 y=c*old
 r=np.hypot(g,y)
 r=np.where(r==0,1,r)
 a=1-g/r
 b=c*(1-y/r)
 phi=r-g-y
 a=np.where((y==0)&(g==0),0,a)
 phi=np.where((y==0)&(g==0),0,phi)
 d=1.01*b+q*a*a
 ap=y*y/r**3
 bp=-c*y*g/r**3
 dp=1.01*bp+2*q*a*ap
 hard=phi-d*(width/q-old)-a*(width-s)>=0
 h=np.where(hard,s-width,s-q*old)
 num=phi+a*h
 den=d+np.where(hard,0,q*a)
 slope=(a+ap*h-(num/den)*(dp+np.where(hard,0,q*ap)))/den
 return w*(old+num/den),w*slope,hard,w*a/den
def norm(a):return np.sqrt(np.sum(a*a))
def dot(x,y):return np.sum(x*y)
rows=[]
for path in sorted(Path('.').glob('packet*.npy')):
 frame,j=map(int,path.stem[6:].split('_'))
 t,p,old,q,w,fn,kn,damp,ns,delta,df,dt=np.load(path).astype('d').T
 assert damp.max()==0
 f,k,hard,K=response(p,old,q,w)
 soft=(old==0)&(p<=0)
 jump=np.zeros(len(p),bool)
 for i in range(1,33):
  u=p+delta*(i/32)
  z,v,hh,_=response(u,old,q,w)
  jump|=hh!=hard
  if i not in [1,2,4,8,16,32]:continue
  on=(soft!=((old==0)&(u<=0)))
  cross=jump|on
  diff=z-f;pred=k*delta*(i/32);err=diff-pred
  for group,idx in [('all',np.ones_like(on)),('sphere',t==1),('other',t==0)]:
   if not idx.any():continue
   fixed=idx&~cross
   sq=dot(diff[idx],diff[idx])
   if sq<=0:continue
   def share(m):return dot(diff[m&idx],diff[m&idx])/sq
   def errshare(m):return dot(err[m&idx],err[m&idx])/max(dot(err[idx],err[idx]),1e-32)
   def rel(x,y):return norm(x-y)/max(norm(y),1e-32)
   rows.append(dict(frame=frame,j=j,group=group,scale=i/32,count=idx.sum(),
      open_close=on[idx].sum(),soft_hard=jump[idx].sum(),cross_share=share(cross),on_share=share(on),hard_share=share(jump),
      err_cross=errshare(cross),err_share_hard=errshare(jump),smooth_error=rel(pred[fixed],diff[fixed]),total_error=rel(pred[idx],diff[idx]),
      smooth_slope=norm(diff[fixed])/max(norm((u-p)[fixed]),1e-32),
      assembled_error=rel((K*delta*i/32)[fixed],diff[fixed]),negative_share=share(k<0),
      sign_switch_share=share((k*v<0)&~cross),smooth_large=share((abs(k)>1000)&~cross),
      force_check=rel(f[idx],fn[idx]),k_check=rel(K[idx],kn[idx]),
      diff_check=rel(diff[idx],df[idx]) if i==32 else np.nan,
      normal_share=dot(df[idx],df[idx])/max(1.e-32,dot(df[idx],df[idx])+dot(dt[idx],dt[idx]))))
a=pd.DataFrame(rows)
a.to_csv('response.csv',index=False)
z=a.groupby(['group','j','scale']).median()
z.to_csv('by_scale.csv')
print(z.loc['all'].xs(1.,level='scale').round(4).T)
print(z.loc['all',15][['cross_share','err_cross','smooth_error','total_error','assembled_error','smooth_slope']].round(4).to_string())
print(z.loc['sphere',15,1.].round(4).to_string())
