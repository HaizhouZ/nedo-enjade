from feedback import FeedbackRule
import torch,numpy as np,sys
sys.path.insert(0,'..')
from library import inputs
from clock import logscale
torch.set_num_threads(2)
policy=FeedbackRule(device='cpu')
P=lambda u:(u.roll(1,-2)+u.roll(-1,-2))*.5
for j in (0,1,3,10,25,50,99,199):
 a=np.load('cache/fb_1075.npy',mmap_mode='r')
 x=torch.tensor(a[j,0]);p,s=torch.tensor(a[j-1]) if j else torch.zeros((2,*x.shape))
 b=policy.step(x,p,s,P)
 f=inputs(x[None],p[None],s[None],P)
 v=sum(f[k]*policy.w[:,i] for i,k in enumerate(policy.terms))*logscale(x[None],p[None],s[None],policy.gain).exp()
 err=float((b-v[0]).norm()/v.norm())
 assert err<1.e-5
 print(j,err)
