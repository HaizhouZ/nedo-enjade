"""Direction diagnostics only. Fixed starts, unmodified acceptance guard and post-trial equations."""
from legacy_pair import *
from training.nedo_fb.policy import Policy
def rowstats(g,d):
    sq=d.square().sum(-1).reshape(-1)
    return [rms(d),peak(d),sq.topk(math.ceil(sq.numel()*.01)).values.sum()/sq.sum().clamp_min(1e-30),cosine(g,d),d.sum((0,1)).norm()]
@torch.no_grad()
def main(k):
    src,ini=sources()
    diag_world.load_model=lambda p:load_eval(Path(p))[0]
    w,probe,net=build(weights(CONFIG.backward,k),src)
    o=w.owners[0]
    o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=no_assembly
    old=get_legacy(weights("twohead",k))
    graph=SymmetricTritonGraph.build(torch.cat((w.edges,w.edges.flip(0)),1),w.n)
    fwd=net.forward
    modes=['direct','redistribute','old_same_rms','old_native','multiply_only']
    choice=torch.zeros((),device='cuda',dtype=torch.long)
    class Shape:
        def __call__(self,**kw):
            g=kw['gradient']
            d=fwd(**kw)
            z=old(gradient=g,history=old.initial_history(g),graph=graph,pinned=w.mask)
            kappa=5*rms(d)
            clip=d*(kappa/d.norm(dim=-1,keepdim=True).clamp_min(1.e-30)).clamp_max(1.)
            redistribute=clip*(rms(d)/rms(clip).clamp_min(1e-30))
            v=torch.stack([d, redistribute, z*(rms(d)/rms(z).clamp_min(1.e-30)), z, d*(peak(redistribute)/peak(d).clamp_min(1e-30))]).index_select(0,choice.view(1))[0]
            self.data=torch.stack(rowstats(g,v))
            return v
    shape=Shape()
    net.forward=shape
    gain=torch.ones((),device='cuda')
    def play():
        z,_=step(w,net,gain,score=False)
        for name,val in zip(['length','peak','top1','cos','sum_d'],shape.data):z[name]=val
        nextd=fwd(gradient=-w.force(),history=w.hist,graph=w.graph,pinned=w.mask,q=None)
        z['nextmax']=peak(nextd)
        return z,torch.stack([x.reshape(()) for x in z.values()])
    def init(fr):
        probe.prepare(fr)
        w.prepare([0],[0])
    for _ in range(2):
        init(605)
        play()
        w.warm+=1
    f=make_replay(play)
    results=[]
    for i,fr in enumerate(range(605,1201,10)):
        for j,mode in enumerate(modes):
            init(fr)
            choice.fill_(j)
            z=f()
            assert z['ok'] and z['move_error']<1.e-6
            results.append(dict(frame=fr,mode=mode,**z))
    save(f'diagnosis/{CONFIG.backward}_{k:06d}_shape.csv',results)
    for mode in modes:
        a=[z for z in results if z['mode']==mode]
        b=[z for z in results if z['mode']=='direct']
        print(mode, *['%s=%.5g'%(key,np.median([z[key] for z in a])) for key in ('length','peak','top1','sum_d','force','net','soc','postg','nextmax')], 'wins',*[sum(x[key]<y[key] for x,y in zip(a,b)) for key in ('force','net','soc','nextmax')],flush=True)
        if mode in ('redistribute','old_same_rms'):
            assert max(abs(x['length']/y['length']-1) for x,y in zip(a,b))<1e-5
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main(int(sys.argv[1]))
