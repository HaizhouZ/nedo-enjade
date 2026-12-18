"""Frozen-weight causal test. Remove the extra input from just one branch. No oracle scalar."""
from response import *
from collections import defaultdict
from training.nedo_fb import rotate
class Split(DualHead):
    def __init__(self,mode):
        super().__init__(True)
        self.mode=mode
    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False):
        assert not trace
        d,l,u=heads(self,gradient,history,pinned,graph,True)
        d0,l0,u0=heads(self,gradient,history,pinned,graph,False)
        if self.mode in ('scale_only','neither'):d=d0
        if self.mode in ('dir_only','neither'):l=l0
        self.next_scale=l
        return d*l.exp()
def net_for(mode,k):
    x=Split(mode).cuda().eval()
    x.load_state_dict(load('absolute',k).state_dict())
    return x
@torch.no_grad()
def main(k):
    src,ini=sources()
    net=net_for('both',k)
    diag_world.load_model=lambda _:net
    w,probe,net=diag_world.build(None,src)
    o=w.owners[0];o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=diag_world.no_assembly
    gain=torch.ones((),device='cuda')
    def reset(fr):
        probe.prepare(fr)
        w.prepare([0],[0])
    def test():
        z,_=step(w,net,gain,score=False)
        z['scale']=rms(net.next_scale.exp())
        return z,torch.stack([v.reshape(()) for v in z.values()])
    for _ in range(2):
        reset(605); test();w.warm+=1
    rows=[]
    for mode in ['both','dir_only','scale_only','neither']:
        net.mode=mode
        f=make_replay(test)
        for j,fr in enumerate(range(605,1201,10)):
            reset(fr)
            assert np.max(np.abs(w.backend.trials[0][:w.n].cpu().numpy()-ini[j]))<1e-6
            for t in range(1,16):
                z=f()
                rows.append(dict(frame=fr,t=t,mode=mode,**z))
                if not z['ok']:break
        del f
        for t in (1,5,10,15):
            live=[r for r in rows if r['mode']==mode and r['t']==t and r['ok']]
            print(k,mode,t,len(live),*[float('%.5g'%np.median([r[f] for r in live])) for f in ('force','net','soc','raw','scale') if live],flush=True)
    save(f'tests/split_{k:06d}.csv',rows)
@torch.no_grad()
def long_test(k,mode):
    z=net_for(mode,k)
    rotate.load_eval=lambda p:(z,k)
    out=Path(f'tests/{mode}_{k:06d}_continuous.json')
    try:rotate.rotate(None,out,ref,600)
    except RuntimeError:
        if not out.is_file():raise
        print('recorded failure',mode,k)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        if len(sys.argv)>2:long_test(int(sys.argv[1]),sys.argv[2])
        else:main(int(sys.argv[1]))
