from check import *
def load(p):return th.load(p,weights_only=True,map_location='cpu')
model=LearnedOptimizer().double()
cases=[Replay(th.load(f'frame900-{r}.pt',weights_only=False,map_location='cpu')) for r in [1,5,15]]
def gn(g):return th.cat([t.flatten() for t in g]).norm().item()
for k in (40000,60000,80000,100000,140000,160000,170000,'chain','old'):
    model.load_state_dict(load(f'train500/weights_{k:06d}.pt' if type(k)==int else ('../fb_chain/train500/weights_170000.pt' if k=='chain' else '../official_fb/train/weights_500000.pt'))['network'])
    for j,c in enumerate(cases):
        h,d=model.encode(c.features,c)
        s=model.scale_controller(h.mean(0,keepdim=True))
        dx=d*(c.h.log_scale[0]+s).clamp_min(MIN_LOG_SCALE).exp()
        loss=c.merit(dx)
        g=th.autograd.grad(loss,dx,retain_graph=True)[0]
        raw=th.autograd.grad(dx,tuple(model.parameters()),g)
        out,_=model(gradient=-c.a['pre']['rhs'].double(),history=c.h,pinned=th.zeros(c.n,dtype=th.bool),graph=c)
        nrm=th.autograd.grad(out,tuple(model.parameters()),g[None])
        print(k,[1,5,15][j],*[float('%.4g'%x) for x in [*s.exp().detach().flatten().tolist(),dx.detach().norm(dim=-1).max().item()*1e3,loss.item(),g.norm().item(),gn(raw),gn(nrm),gn(raw[-4:]),gn(raw[-8:-4])]],flush=True)
ck=load('train500/checkpoint.pt')
print('checkpoint',ck['step'])
for k,o in ck['optimizers'].items():
 for key in list(o['state'].values())[0]:
    vals=[v[key] for v in o['state'].values() if isinstance(v[key],th.Tensor)]
    if vals: print(k,key,max(v.abs().max().item() for v in vals),all(th.isfinite(v).all() for v in vals))
