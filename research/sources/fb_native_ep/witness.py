from recover import *
def info(p):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 d=rel(p['dx']);z=F-(K@d[:,:,None]).squeeze(-1);v=norm(u+tan(d))*300
 R=dot(z,n).relu()*mu;R0=dot(p['st'][:,:3].double(),n).relu()*mu;raw=norm(tan(z));f=norm(tan(F));T=norm(tan(p['rec'].double()))
 return {tuple(map(int,k)):np.array(r) for k,r in zip(p['keys'].tolist(),t.stack([R0,R,f,raw,T,v,(R-T)*v],1).tolist())}
d={m:[info(p) for p in t.load(base/f'905_{m}.pt',map_location='cpu',weights_only=True)[1][:-1]] for m in ('native','literal','pcg')}
for k in sorted(d['native'][-1],key=lambda k:-d['native'][-1][k][-1])[:5]:
 print(k)
 for m in d:print(m,d[m][-1].get(k))
