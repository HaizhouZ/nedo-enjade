from decompose import *
import pandas as pd
def recover(a,dx):
 n=a['n'];q=a['q'];c=a['c'];w=a['w'];mu=a['mu'];rho=q*c
 y=rel(a['x']+dx,a['p'])
 gap=dot(n,y)-a['g']
 dy=y-a['ref']
 s=dy-dot(n,dy)[:,None]*n
 L=dot(n,a['l'])
 T=a['l']-L[:,None]*n
 r=rho*L-gap-mu*np.linalg.norm(s,axis=1)
 u=(rho/mu)[:,None]*T-mu[:,None]*s
 norm=np.linalg.norm(u,axis=1)
 def root(y,m):
  soft=y<w*(m+1)
  return np.maximum(0.,(y-np.where(soft,0.,w))/((m+soft.astype(float))*rho))
 f=root(r,1)
 slide=norm>rho*f
 load=np.where(slide,root(r+norm,2),f)
 tang=np.where(slide,load,norm/rho)
 return load[:,None]*n+(mu*tang/np.maximum(norm,1e-30))[:,None]*u,load,gap
def analyze(frame,j):
 prefix=f'w96d1/{frame}-{j}-'
 a,pre=read('pre',prefix)
 b,d=read('step',prefix)
 dx=np.zeros_like(a['x']);dx[:len(d['d'])]=d['d']
 p=rel(dx,a['p'])
 f,L,gap=recover(a,0.)
 f1,L1,gap1=recover(a,dx)
 jac=dot(p,(recover(a,-1e-6*dx)[0]-recover(a,1e-6*dx)[0])/2e-6)
 W=dot(p,f)
 J=dot(rel(dx,b['p']),b['l'])
 keep=np.isin(a['keys'],b['keys'][b['same']])
 ix=np.searchsorted(a['keys'],b['keys'][b['same']])
 assert np.array_equal(a['keys'][ix],b['keys'][b['same']])
 before=dot(dx[:len(d['d'])],pre['b']-pre['bulk']).sum()
 return dict(frame=frame,j=j,num=len(f),loaded=(L>0).sum(),released=((L>0)&(L1==0)).sum(),live=(L1>0).sum(),pre_W=W.sum(),pre_check=before,pre_W_released=W[L1==0].sum(),pre_W_gone=W[~keep].sum(),pre_W_normal=np.sum(L*dot(p,a['n'])),jac=jac.sum(),recover_W=dot(p,f1).sum(),retained_W=dot(p,f1)[keep].sum(),post_W=J.sum(),max_recovery_error=np.max(abs(f1[ix]-b['l'][b['same']])),L_max=L.max(),min_gap_mm=gap.min()*1000)
if __name__=='__main__':
 t=pd.DataFrame([analyze(k,j) for k in (760,761,762) for j in range(1,5)])
 print(t[t.j==2].round(6).T.to_string())
 t.to_csv('contact.csv',index=False)
