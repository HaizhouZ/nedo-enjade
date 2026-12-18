"""Keep solver state paired, switch only policy, first proposal length, or diagnostic observation."""
from diag_trace import *

def second(w,net,early,with_more):
    o=w.owners[0]
    op=w.local.contacts[o]
    be=w.backend
    n=w.n
    g=-w.force()
    a=w.hist.clone()
    q=local_units(w.context,torch.stack(w.contact_stiffness))
    out={}
    def action(which,label,x=g,h=a):
        d=which(gradient=x,history=h,pinned=w.mask,graph=w.graph,q=q)
        e,m=check(w,d)
        out[label]=rms(d)
        out[label+'_max']=peak(d)
        out[label+'_limit']=torch.maximum(e,m)
        return d
    d=action(net,'late')
    de=action(early,'early')
    if with_more:
        action(net,'reset',h=torch.zeros_like(a))
        action(net,'bulk',x=op.free.r[:n][None])
        action(net,'actual',x=-op.rhs[:n][None])
        action(net,'nog',h=torch.cat((torch.zeros_like(g),a[...,3:]),-1))
        action(net,'nod',h=torch.cat((a[...,:3],torch.zeros_like(g)),-1))
    out['cos']=cosine(d,de)
    out['gain']=rms(d)/rms(g)
    out['gmax']=peak(g)
    out['pre']=rms(g)
    out['force']=rms(op.rhs[:n])
    out['bulk0']=rms(op.free.r[:n])
    out['contact0']=rms(g-op.free.r[:n])
    out['dual0']=rms(op.free.r[:n]+op.rhs[:n])
    out['threshold']=w.max_move_sq.sqrt().squeeze()
    if with_more:
        full=torch.nn.functional.pad(d,(0,0,0,be.trials[0].shape[0]-n))
        valid=w.local.training_quadratic(w,full)
        ad=w.local.frozen[o][1]-g[0]
        out['quad_ok']=valid.float().sum()
        out['quad']=w.local.frozen[o][0]
        out['quad_opt']=-dot(g,d)/dot(d,ad).clamp_min(1e-30)
        out['quad_ratio']=dot(d,ad)/(-dot(g,d)).clamp_min(1e-30)
        out['quad_rad']=dot(d,w.local.frozen[o][1])
    return out,torch.stack([t.reshape(()) for t in out.values()])
@torch.no_grad()
def main():
    src,ini=sources()
    tag=lambda k:f'{arm}/run/weights_{k:06d}.pt'
    w,probe,net=build(tag(400000),src)
    early=load_model(tag(6000))
    gain=torch.ones((),device='cuda')
    def reset(i):
        probe.prepare(i)
        w.prepare([0],[0])
    for _ in range(2):
        reset(605);step(w,net,gain,False);second(w,net,early,True);w.warm+=1
    first=make_replay(lambda:step(w,net,gain,False))
    old=make_replay(lambda:step(w,early,gain,False))
    nextstep=make_replay(lambda:second(w,net,early,True))
    rows=[]
    for ga in [-1,1,0.5,0.25,0.125,0.0625,0.03125,0.,.99,1.01]:
        gain.fill_(ga if ga>=0 else 1.)
        for i,k in enumerate(range(605,1201,10)):
            reset(k)
            a=old() if ga<0 else first()
            if ga in (.99,1.01) or not a['ok']:b={}
            else:b=nextstep()
            rows.append(dict(arm=arm,frame=k,ga=ga,**{'a_'+key:v for key,v in a.items()},**{'b_'+key:v for key,v in b.items()}))
        group=rows[-60:]
        valid=[r for r in group if r['a_ok']]
        print(arm,ga,len(valid),*[sum(r.get(key,1e9)<=1 for r in valid) for key in ['b_late_limit','b_early_limit','b_reset_limit']],*[round(float(np.median([r.get(key,np.nan) for r in valid])),6) for key in ['a_total','a_quad','a_soc','a_rad','a_postg','b_late','b_late_limit','b_quad_ratio']],flush=True)
        save(f'diagnosis/{arm}_cross.csv',sorted(rows,key=lambda r:-len(r)))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
