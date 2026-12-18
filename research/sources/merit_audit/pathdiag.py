from split import *
def runpath(path):
 with np.load(path) as data:
  f={k:data[k].astype(float) for k in data.files}
 y=f['y'];du=f['du'];h=f['h'];n=h[:,4:7];ax=np.eye(3)[abs(n).argmin(1)];u=np.cross(n,ax);u=u/np.linalg.norm(u,axis=1,keepdims=True);v=np.cross(n,u)
 mu,eta,radius=f['info'].T
 slip=y-f['ref'];cx,cy=f['ct'].T;q=f['q'];s=.5*(cx+cy)
 dx=dot(du,u);dy=dot(du,v);sx=dot(slip,u);sy=dot(slip,v)
 no=f['oldn'];ok=f['same'].astype(bool);same=ok&(dot(no,n)>.5)
 ep=h[:,7]
 def rec(z):
  p=f['oldf']-z*f['Kdu'];ln=dot(p,no);L=ln.clip(min=0)*same
  def project(p,N):
   t=p-dot(p,N)[:,None]*N
   return t*np.minimum(1.,mu*L/np.maximum(np.linalg.norm(t,axis=1),1e-30))[:,None]
  force=L[:,None]*n+project(project(p,no),n)
  force[~ok]=h[~ok,:3]
  return force
 def work(z,P):
  x=sx+z*dx;yy=sy+z*dy
  R=mu*np.maximum(0,dot(P,n));U=dot(P,u);V=dot(P,v);length=np.hypot(U,V)
  scale=np.minimum(1.,R/np.maximum(length,1.e-10));U*=scale;V*=scale
  b=s*(R-np.minimum(length,R));a=np.maximum(np.hypot(x,yy),1e-10);root=np.hypot(a,b)
  num=s*a*a/(root+b);den=s*np.minimum(length,R)+2*b*a/(a+b+root)
  def resp(pr,sl,C):return np.where(R>0,pr-(den*sl+num*pr)/np.maximum((1+q)*num+q*C*den,1e-20),0.)
  return -ep*(resp(U,x,cx)*dx+resp(V,yy,cy)*dy)
 P0=rec(0.);P1=rec(1.);ref=h[:,:3];err=np.linalg.norm(P1-ref)/max(1.e-30,np.linalg.norm(ref))
 ret=[err]
 for order in [12,24]:
  a=b=0.
  for z,w in zip(*np.polynomial.legendre.leggauss(order)):
   t=(z+1)/2
   a+=w/2*work(t,rec(t)).sum()
   b+=w/2*work(t,P0).sum()
  ret.extend([a,b])
 ret.extend([np.maximum(0,dot(p,n)).sum() for p in (P0,ref)])
 return ret
if __name__=='__main__':
 with mp.Pool(6) as pool:
  vals=pool.map(runpath,sorted(Path('.').glob('*_*_*.npz')))
 np.savetxt('path.csv',vals,delimiter=',',header='err,integrated12,prior12,integrated,prior,L0,L1',comments='')
