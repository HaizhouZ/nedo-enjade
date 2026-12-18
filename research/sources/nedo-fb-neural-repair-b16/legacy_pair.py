"""Evaluate our SOC-FB two-head weights and single-head candidates in identical trial worlds."""
from diag_trace import *
import diag_world
from training.nedo_fb import validate
from training.nedo_fb import rotate as rotation
from training.nedo_fb.triton_graph import SymmetricTritonGraph
sys.path.insert(0,str(Path.home()/"Documents/nedo-official"))
sys.path.append(str(Path('../official_repro/deps').resolve()))
from nedo.nn.network import LearnedOptimizer
from nedo.state import History

class Old(torch.nn.Module):
    physics=False
    def __init__(self,p):
        super().__init__()
        ck=torch.load(p,map_location='cpu',weights_only=True)
        self.net=LearnedOptimizer(**ck['config']['network'])
        self.net.load_state_dict(ck['network'])
    def initial_history(self,x):
        return x.new_zeros(*x.shape[:-1],10)
    def forward(self,*,gradient,history,pinned,graph,**kwargs):
        h=history
        prev=History(h[...,:3],h[...,3:6],torch.where(h[:,:1,9:]>0,h[:,:1,6:9],math.log(self.net.initial_scale)))
        d,self.new=self.net(gradient=gradient,history=prev,pinned=pinned,graph=graph)
        return d
    def commit(self,history,gradient,applied,accepted,pinned):
        z=torch.cat([self.new.last_gradient,applied,self.new.log_scale.expand_as(applied),torch.ones_like(applied[...,:1])],-1)
        return torch.where(accepted[:,None,None],z,history)

def weights(label,k):
    root=Path('../nedo-fb-natural-schur-soc-500k') if label=='twohead' else Path(label)
    return root/f'run/weights_{k:06d}.pt'
def change_graph(w):
    edges=torch.cat((w.edges,w.edges.flip(0)),1)
    w.graph=SymmetricTritonGraph.build(edges,w.n)
def get_legacy(p):return Old(p).cuda().eval()
@torch.no_grad()
def compare(label,ks):
    src,ini=sources()
    isold=label=='twohead'
    if isold:diag_world.load_model=get_legacy
    else:diag_world.load_model=lambda p:load_eval(Path(p))[0]
    w,probe,net=build(weights(label,ks[0]),src)
    if isold:change_graph(w)
    o=w.owners[0]
    o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=no_assembly
    alpha=torch.ones((),device='cuda')
    def setup(fr):
        probe.prepare(fr)
        w.prepare([0],[0])
    def one():return step(w,net,alpha,score=False)
    for _ in range(2):
        setup(605)
        one()
        w.warm+=1
    f=make_replay(one)
    for k in ks:
        if k!=ks[0]:
            ck=torch.load(weights(label,k),map_location='cpu',weights_only=True)
            (net.net if isold else net).load_state_dict(ck['network'])
        rows=[]
        for index,frame in enumerate(range(605,1201,10)):
            setup(frame)
            assert np.max(np.abs(w.backend.trials[0][:w.n].cpu().numpy()-ini[index]))<1.e-6
            for t in range(1,16):
                z=f()
                rows.append(dict(label=label,k=k,frame=frame,outer=t,**z))
                if not z['ok']:break
        name=f'diagnosis/{label}_{k:06d}_trial.csv'
        save(name,rows)
        for t in (1,2,5,10,15):
            good=[r for r in rows if r['ok'] and r['outer']==t]
            med=lambda key:float(np.median([r[key] for r in good])) if good else float('nan')
            print(label,k,t,len(good),*[float('%.5g'%x) for x in (med('force'),med('net'),med('soc'),med('g'),med('raw')*1e3,med('rawmax')*1e3)],flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        compare(sys.argv[1],list(map(int,sys.argv[2:])))
