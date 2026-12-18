from stats import *
t.set_num_threads(2)
r,d,s,l,m,u=sample()
for j in [0,1,2,3,5,10,14]:
 x=r[:,j]
 y=d[:,j]/m[:,j].exp()
 print(j,'r/d',x.norm(dim=2).quantile(t.tensor([.05,.25,.5,.75,.95],device='cuda')).tolist(),y.norm(dim=2).quantile(t.tensor([.05,.25,.5,.75,.95],device='cuda')).tolist(),'cos',t.nn.functional.cosine_similarity(x,y,dim=2).mean().item(),y.mean((0,1)).cpu().numpy())
