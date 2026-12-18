"""Test the identical network direction on the same starts. Only use pre-step assembly for scalar diagnostics."""
from diag_trace import *

def replay_ray(w,net,scale_override):
    o=w.owners[0]
    op=w.local.contacts[o]
    be=w.backend
    n=w.n
    g=-w.force()
    q=local_units(w.context,torch.stack(w.contact_stiffness))
    d=net(gradient=g,history=w.hist,pinned=w.mask,graph=w.graph,q=q)
    full=torch.nn.functional.pad(d,(0,0,0,be.trials[0].shape[0]-n))
    pre=dict(before=rms(op.rhs[:n]),pre_net=op.rhs[:n].sum(0).norm(),pre_rhs=rms(g),step=rms(d),limit=torch.maximum(*check(w,d)),cos=cosine(d,g))
    valid=w.local.training_quadratic(w,full)
    ad=w.local.frozen[o][1]-g[0]
    curv=dot(d,ad)
    slope=dot(d,g)
    descent=(curv>0)&(slope<0)&valid.all()
    alpha=torch.where(descent,-slope/curv,0.)
    beta=torch.where(scale_override>=0,scale_override,alpha)
    rec,_=step(w,net,beta,score=False)
    rec.update(**pre,alpha=alpha,beta=beta,descent=descent.float(),curv=curv,slope=slope,pred=beta*slope+.5*beta.square()*curv)
    return rec,torch.stack([t.reshape(()) for t in rec.values()])
@torch.no_grad()
def main():
    src,ini=sources()
    w,probe,net=build(f'{arm}/run/weights_400000.pt',src)
    a=torch.ones((),device='cuda')
    def reset(k):
        probe.prepare(k)
        w.prepare([0],[0])
    for _ in range(2):
        reset(605)
        step(w,net,a,score=False); replay_ray(w,net,a);w.warm+=1
    first=make_replay(lambda:step(w,net,a,score=False))
    ray=make_replay(lambda:replay_ray(w,net,a))
    rows=[]
    for i,k in enumerate(range(605,1201,10)):
        for kind in ('after1','zero2','all'):
            reset(k)
            if kind!='all':
                a.fill_(1.)
                r=first()
                if not r['ok']:continue
                a.fill_(-1. if kind=='after1' else 0.)
            else:
                a.fill_(-1.)
            for t in range(1 if kind=='all' else 2,3 if kind=='zero2' else 16):
                b=ray()
                rows.append(dict(arm=arm,frame=k,kind=kind,outer=t,**b))
                if not b['ok']:break
        if (i+1)%10==0:
            save(f'diagnosis/{arm}_ray.csv',rows)
            print(arm,i+1,len(rows),flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
