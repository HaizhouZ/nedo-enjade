"""Compare the physical and proximal cone equations at fixed incoming contacts."""
import numpy as np,pandas as pd,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'soc_audit'))
from contact import read,rel,dot,merit,recover
def soc(a,D,f,prox):
 n=a['n'].copy()
 n/=np.linalg.norm(n,axis=1)[:,None]
 mu=a['mu'];c=a['c'];rho=c*a['q'];k=np.sqrt(c)
 z=rel(a['x']+D,a['p'])
 gap=dot(n,z)-a['g']
 y=z-a['ref']
 s=y-dot(n,y)[:,None]*n
 L=dot(f,n)
 T=f-L[:,None]*n
 dl=f-a['l']; dn=dot(n,dl); dt=dl-dn[:,None]*n
 g=gap+np.minimum(rho*L,a['w'])+mu*np.linalg.norm(s,axis=1)
 x=k*L;u=T*(k/mu)[:,None]
 b=(g+prox*rho*dn)/k
 v=(mu/k)[:,None]*s+prox*(rho/k/mu)[:,None]*dt
 w=2*(x[:,None]*u+b[:,None]*v)
 t=x*x+b*b
 p=dot(u,u)+dot(v,v)
 sp=np.sqrt(t+p+np.linalg.norm(w,axis=1))
 cross=x[:,None]*v-b[:,None]*u
 sm=np.sqrt((t-p)**2+4*dot(cross,cross))/np.maximum(sp,1e-30)
 f0=.5*(sp+sm)-x-b
 ft=w/np.maximum(sp+sm,1e-30)[:,None]-u-v
 return .5*np.sum(f0*f0+dot(ft,ft))
def check(k,j):
 tag='w128d1' if k==741 else 'w96d1'
 prefix=f'../soc_audit/{tag}/{k}-{j}-'
 a,d0=read('pre',prefix);b,d=read('step',prefix)
 D=np.zeros_like(a['x']);D[:len(d['d'])]=d['d']
 # Orthonormal basis in real arithmetic for an independent root check
 unit={**a,'n':a['n']/np.linalg.norm(a['n'],axis=1)[:,None]}
 lam,L,gap=recover(unit,D)
 matched=b['same'];old=np.searchsorted(a['keys'],b['keys'][matched])
 assert np.array_equal(a['keys'][old],b['keys'][matched])
 measured=lam.copy();measured[old]=b['l'][matched]
 x={k:v[old] if k not in ['q','x','w'] else v for k,v in a.items()}
 other=merit(**b)
 oldphys=soc(a,D,lam,0)
 fd=lambda eps: dot(rel(D,a['p']),(recover(unit,-eps*D)[0]-recover(unit,eps*D)[0])/(2*eps)).sum()
 nxt,bload,_=recover(b,0.)
 reset=other[~matched].sum()
 return dict(frame=k,j=j,total=len(L),matched=len(old),old_recovered_maxerror=np.abs(measured-lam).max(),root_prox=soc(a,D,lam,1),physical=oldphys,real_prox_matched=soc(x,D,measured[old],1),real_phys_matched=soc(x,D,measured[old],0),same_after=other[matched].sum(),new_after=reset,all_after=other.sum(),measured=d['metric'].sum(),next_lambda_delta=np.linalg.norm(nxt-b['l']),lambda_norm=np.linalg.norm(b['l']),fd=fd(1e-6),fd2=fd(1e-7))
if __name__=='__main__':
 t=pd.DataFrame([check(k,j) for k in (760,761,762) for j in range(1,5)]+[check(741,6)])
 t.to_csv('dual.csv',index=False)
 print(t[t.j.isin([2,6])].T.to_string())
