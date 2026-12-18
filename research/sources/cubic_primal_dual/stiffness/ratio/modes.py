import torch,csv
def basis(x,m,mat):
 z=torch.zeros_like(x);z[:,2]=1
 t=torch.zeros_like(x);t[:,0]=1
 spin=torch.stack((-x[:,1],x[:,0],x[:,2]*0),1)
 wave=torch.tensor([1.,-1.,1.,-1.,1.],device=x.device).repeat_interleave(2601)[:,None]
 V=torch.stack([z,t,spin,z*wave,t*wave])
 # Along straight-line infinitesimal spin, rotational invariance gives
 # v^T Hmaterial v = -grad(material) dot x''(theta).
 den=(V.square()*m).sum((1,2))
 stress=(x[:,:2]*mat[:,:2]).sum()
 den[2]+=stress
 return V,den,stress
def write(path,records):
 with open(path,'w') as fp:
  w=csv.writer(fp);w.writerow('frame j rms_N mode bulk stress_spin normal friction cloth ball ground chiN chiT chi'.split())
  for k,j,rms,den,stress,N,T,cloth,ball,ground in records:
   assert den.min()>0
   for mode,line in zip(['z','x','spin','layerZ','layerX'],torch.stack([den,stress.expand_as(den),N,T,cloth,ball,ground,N/den,T/den,(N+T)/den],1).tolist()):
    w.writerow([k,j,float(rms),mode,*line])
