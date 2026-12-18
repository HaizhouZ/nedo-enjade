"""Observe actual per-example head gradients using a real randomized training batch, with weights held fixed."""
from pathlib import Path
import os,sys,csv,json
import torch
from dataclasses import replace
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'audit'))
import fb
from linear import capture,action,stats
from check import model
from training.triton_layer_norm import fuse_layer_norms
def live(op):
    status,rows,keys,hs,dat,c,p=op.inputs
    ix=rows.flatten()[:min(int(status[0,1]),op.cap)].long()
    ix=ix[(ix>=0)&(ix<op.cap)]
    ix=ix[c.flatten()[ix]>0]
    return ix
def snapshot(op):
    ix=live(op)
    return ix,op.inputs[3].reshape(-1,8)[ix,4:7].double()
def inspect(op,pre):
    ix=live(op)
    state=op.inputs[3].reshape(-1,8)[ix]
    f=state[:,:3].double()
    key=op.inputs[2].reshape(2,-1)[:,ix]
    keep=(key==op.keys.reshape(2,-1)[:,ix]).all(0)
    assert torch.equal(f,torch.where(keep[:,None],op.old[ix,17:20].double(),0.))
    mu=op.inputs[4].reshape(-1,op.cap)[12,ix][keep].double()
    lam=f[keep]
    n2=state[keep,4:7].double()
    oldid,n1=pre
    order=torch.argsort(oldid)
    pose=order[torch.searchsorted(oldid[order],ix[keep])]
    assert torch.equal(oldid[pose],ix[keep])
    n1=n1[pose]
    n1,n2=[torch.nn.functional.normalize(t,dim=-1) for t in (n1,n2)]
    def violation(n):
        L=(lam*n).sum(1)
        return (lam-L[:,None]*n).norm(dim=1)-mu*L
    old=violation(n1);new=violation(n2)
    loaded=lam.norm(dim=1)>1.e-4
    return dict(persist=len(lam),loaded=int(loaded.sum()),outside_old=int(((old>1.e-4)&loaded).sum()),outside_new=int(((new>1.e-4)&loaded).sum()),outside_001=int(((new>.01)&loaded).sum()),violation_peak=max(0.,float(new.max())) if len(new) else 0.,larger=int((new>old+1.e-4).sum()))

def run(name):
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 cfg=replace(cfg,solver=replace(cfg.solver,initialization='adaptive'),train=replace(cfg.train,pool_size=8,batch_size=8))
 gen=torch.Generator().manual_seed(cfg.seed)
 torch.manual_seed(cfg.seed)
 net=model(name).train()
 fuse_layer_norms(net)
 saved=torch.empty(8,3,device='cuda')
 z=torch.empty_like(saved)
 def watch(layer,inputs,out):
    z.copy_(out.detach().reshape(8,3))
    def backward(g):
        saved.copy_(g.reshape(8,3))
    out.register_hook(backward)
 net.scale_head[-1].register_forward_hook(watch)
 pool=fb.Pool(cfg,net,torch.device('cuda:0'),gen)
 rows=[]
 for ix in range(2):
    if ix:pool.rotate()
    w=pool.world
    n=w.n
    original=w.local.before_trial
    db=torch.zeros((8,2,3),device='cuda',dtype=torch.float64)
    def measure(world,full):
        original(world,full)
        for i,o in enumerate(w.owners):
            dt=full[i,:n].double()
            db[i,0].copy_((dt*w.backend.outputs[o][:n]).sum(0))
            db[i,1].copy_((dt*torch.from_dlpack(o.assembly.data.rhs).view(-1,3)[:n]).sum(0))
    w.local.before_trial=measure
    for j in range(1,11):
        ids=torch.randperm(8,generator=gen).tolist()
        snaps=[snapshot(w.local.contacts[o]) for o in w.owners]
        packed=[capture(w.local.contacts[o]) for o in w.owners]
        pre=[(w.backend.outputs[o][:n].double(),-w.local.contacts[o].free.r[:n].double()) for o in w.owners]
        before=torch.stack([w.local.contacts[o].rhs[:n].square().sum(-1).mean().sqrt() for o in w.owners])
        old=w.hist.log_scale.clone().reshape(8,3)
        saved.fill_(float('nan'))
        valid,finite,_,_=w.run(ids,True)
        assert finite and torch.isfinite(saved).all()
        assert torch.allclose(net.scale_head[-1].bias.grad,saved.sum(0),atol=1e-5,rtol=1e-5)
        dx=w.hist.last_update
        for r,i in enumerate(ids):
            o=w.owners[i];op=w.local.contacts[o]
            g=w.local.frozen[o][1]+op.g[:n]
            raw=(dx[i].double()*g.double()).sum(0)
            prev=old[i]
            factor=(w.hist.log_scale[i,0]-prev).exp()
            grad=saved[r]
            rms=op.rhs[:n].square().sum(-1).mean().sqrt()
            if not valid[r]:continue
            d=dx[i].double()
            an,asc,ast,fs,fn=action(packed[i],d)
            b,bulk=pre[i]
            post=-op.rhs[:n].double()
            nxt=-w.backend.outputs[o][:n].double()
            Q=w.local.frozen[o][1].double()
            S=op.g[:n].double()
            dot=lambda t:float((d*t).sum())
            sym=0.5*(asc+ast)
            corrected=Q-an+sym
            rows.append(dict(**inspect(op,snaps[i]),mesh=len(packed[i][0]),plane=packed[i][-1],kn=dot(an),ks=dot(asc),quad=dot(Q),soc=dot(S),corrected=dot(corrected+S),corrected_Q=dot(corrected),post=dot(post),nxt=dot(nxt),post_plus_soc=dot(post+S),load_error=float((fs+bulk-b).norm()),load_norm=float(b.norm()),native_error=abs(dot(fn+bulk)-float(db[i,1].sum())),next_cos=stats(post,nxt),cos_pre=stats(Q,post),cos_grad=stats(Q+S,post),cos_next=stats(Q+S,nxt),cos_corrected=stats(corrected+S,post),cos_corrected_Q=stats(corrected,post),cos_symmetric=stats(sym,asc),norm_next=float(nxt.norm()),norm_post=float(post.norm()),norm_current=float((Q+S).norm()),norm_fixed=float((corrected+S).norm()),norm_skew=float((asc-ast).norm()/2),norm_symmetric=float(sym.norm()),model=name,source=pool.source,outer=j,sample=i,budget=pool.episodes[i].budget,valid=int(valid[r]),finite=int(finite),graph=int(w.capture is not None),before_N=float(before[i]),after_N=float(rms),max_step_mm=float(dx[i].norm(dim=-1).max()*1000),mult_max=float(factor.max()),soc_J=float(op.metric.sum()),raw_common=float(raw.sum()),native_common=float((raw+db[i,0]-db[i,1]).sum()),db=float(db[i,0].sum()),db_native=float(db[i,1].sum()),grad_norm=float(grad.norm()),min_logit=float(z[r].min()),max_logit=float(z[r].max()),max_slope=float((1.-(z[r]*.5).tanh().square()).amax()),status=int(w.status[i]),diag=int(w.diag[i][0]),grad_x=float(grad[0]),grad_y=float(grad[1]),grad_z=float(grad[2]),batch_cos=float(torch.nn.functional.cosine_similarity(grad,net.scale_head[-1].bias.grad,dim=0))))
        if not all(valid):break
 with (home/'consistency'/(name+'_geometry.csv')).open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
 print(name,len(rows),max(rows,key=lambda r:r['after_N']))
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(sys.argv[1])
