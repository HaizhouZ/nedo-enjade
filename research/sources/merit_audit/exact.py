from split import *
import torch as t
sys.path.insert(0,'../merit_unit')
from potential import work
def diag(path):
 with np.load(path) as d:
  f={k:t.as_tensor(d[k],dtype=t.float64) for k in d.files}
 y=f['y'];du=f['du'];h=f['h'];n=h[:,4:7];a=t.eye(3,dtype=t.double)[n.abs().argmin(1)];u=t.linalg.cross(n,a);u=u/u.norm(dim=1,keepdim=True);v=t.linalg.cross(n,u)
 mu,eta,radius=f['info'].T
 slip=y-f['ref'];c=f['cn'];cx,cy=f['ct'].T
 L=dot(h[:,:3],n).relu();U=dot(h[:,:3],u);V=dot(h[:,:3],v)
 dn=dot(du,n);dx=dot(du,u);dy=dot(du,v);sx=dot(slip,u);sy=dot(slip,v)
 _,(val,fn,fx,fy,kn,kx,ky)=work(dn,dx,dy,L,U,V,dot(y,n)-radius,sx,sy,c,cx,cy,f['q'],f['width'],mu,eta,dot(slip,n))
 ep=h[:,7]
 nf=-fn*dn*ep;tf=-(fx*dx+fy*dy)*ep;nk=-.5*kn*dn**2*ep;tk=-.5*(kx*dx**2+ky*dy**2)*ep
 normal=ep*val-tf-tk
 # Diagnostic integral along a straight tangential path at the post state.
 # Keep transported traction, frame and compliance fixed to isolate endpoint extrapolation.
 R=mu*L;length=t.hypot(U,V);ratio=(R/length.clamp_min(1.e-10)).clamp_max(1);U=U*ratio;V=V*ratio
 b=.5*(cx+cy)*(R-t.minimum(length,R));s=.5*(cx+cy);q=f['q']
 def integr(order):
  result=0
  for z,w in zip(*np.polynomial.legendre.leggauss(order)):
   x=sx+(z+1)/2*dx;y=sy+(z+1)/2*dy
   a=t.hypot(x,y).clamp_min(1e-10);root=t.hypot(a,b)
   num=s*a*a/(root+b);den=s*t.minimum(length,R)+2*b*a/(a+b+root)
   def resp(pr,sl,C):return t.where(R>0,pr-(den*sl+num*pr)/((1+q)*num+q*C*den).clamp_min(1e-20),0.)
   result=result-.5*w*ep*(resp(U,x,cx)*dx+resp(V,y,cy)*dy)
  return result.sum().item()
 base=run(path)
 base.update(nf=nf.sum().item(),nk=nk.sum().item(),tf=tf.sum().item(),tk=tk.sum().item(),normal=normal.sum().item(),cap=(normal-nf-nk).sum().item(),neg_t=(tf+tk).sum().item(),err=((ep*val).sum()-f['contact']).item(),integral=integr(16),integral32=integr(32),deg=((R>0)&(length==0)&(sx+dx==0)&(sy+dy==0)).sum().item())
 return base
if __name__=='__main__':
 paths=sorted(Path('.').glob('*_*_*.npz'))
 with mp.Pool(6) as p,open('exact.csv','w') as f:
  for i,x in enumerate(p.imap(diag,paths)):
   if i==0:w=csv.DictWriter(f,fieldnames=x);w.writeheader()
   w.writerow(x)
