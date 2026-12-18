import numpy as np, scipy.sparse as sp, os,csv, multiprocessing as mp
from pathlib import Path
q=np.load('../spatial_modes/basis.npz')
W=q['U'][:,1:9].T*np.sqrt(q['D'])[None,:]
def run(f):
 d=np.load(f);n=len(d['mass']);D=d['diag'].astype(float)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3)).tocsr()
 H+=sp.bsr_matrix((D,np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
 H=(H+H.T)*.5
 b=d['rhs'].astype(float).ravel();t=np.load('sol_'+f.name)['exact'].ravel()
 l=(W.T@(W@t.reshape(5,2601,3))).ravel()
 a=np.cross([0.,0.,1.],d['xyz'])*d['mass'][:,None];a=a.ravel()
 native=d['r'].astype(float).ravel();v=d['fb'].astype(float).ravel()
 data={}
 def add(key,x,h):
  data[key]=[(2*(b@x)-x@h)/(b@t),l@x/(l@t),a@x/(a@t),x@t/(t@t),np.linalg.norm(x-native)/np.linalg.norm(native)]
 for name,x in [('FB',v),('Unit',d['new'].astype(float).ravel()),('native',native)]:
  h=H@x;add(name,x,h);s=max(0.,b@x)/(x@h);add(name+'opt',s*x,s*h)
 inv=np.linalg.inv(D);diag=H.diagonal()
 for name,P,restart in [('CG',lambda r:r,99),('scalar',lambda r:r/diag,99),('SD',None,1),('restart2',None,2),('block',None,99)]:
  if P is None:P=lambda r:np.einsum('nij,nj->ni',inv,r.reshape(-1,3)).ravel()
  x=np.zeros_like(b);r=b.copy();z=P(r);p=z.copy();g=r@z
  if name=='block':
   u=v.copy();hu=H@u
   A=np.zeros((n*3,5))
   for j in range(5):
    sl=slice(j*7803,(j+1)*7803)
    A[sl,j]=np.cross([0.,0.,1.],d['xyz'][j*2601:(j+1)*2601]).ravel()
   HA=H@A
  for i in range(1,9):
   h=H@p;den=p@h;alpha=g/den;x+=alpha*p;r-=alpha*h
   if i in (1,2,4,7,8):add(name+str(i),x,b-r)
   if name=='block':
    cf=(h@A)/den;A-=p[:,None]*cf;HA-=h[:,None]*cf
    if i in (1,2,4,7):
     for name2,B,HB in [('rot5',A,HA),('rot1',A.sum(1,keepdims=True),HA.sum(1,keepdims=True))]:
      y=np.linalg.solve(B.T@HB,B.T@r);add(name2+'_'+str(i),x+B@y,b-r+HB@y)
    c=(u@h)/den;u-=c*p;hu-=c*h;s=(u@r)/(u@hu);add('aug'+str(i),x+s*u,b-r+s*hu)
   z=P(r);gn=r@z;p=z if i%restart==0 else z+(gn/g)*p;g=gn
 return f.name,data
if __name__=='__main__':
 files=sorted(Path('.').glob('fb_*.npz'))
 with mp.Pool(6) as pool:res=pool.map(run,files,chunksize=3)
 with open('krylov.csv','w') as out:
  w=csv.writer(out);w.writerow(['system','method','energy','low','rotation','projection','native_diff'])
  for f,d in res:
   for k,val in d.items():w.writerow([f,k,*val])
 for k in res[0][1]:print(k,np.median([d[k] for f,d in res],0).round(6))
