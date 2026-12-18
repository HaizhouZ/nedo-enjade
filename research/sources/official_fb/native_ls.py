from evaluate import *
from fb import Area
from sphere import target,n,body
from fixed_sampler import advance_recorded_frame
import math,csv
class Targets:
    def __getitem__(self,i):return target(i+1)
@torch.no_grad()
def main():
    a=np.load('warm/710.npz')
    clip.state=a['q'],a['v'],a['y']
    clip.targets=Targets()
    net=LearnedOptimizer().cuda().eval()
    net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    from enjade import SimulationCfg
    cfg=SimulationCfg(dt=1/300,sweeps=50); cfg.solver.inner=100; cfg.solver.linesearch=True; cfg.solver.hybrid_dat_coordinates="auto"
    area=Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
        s=AcceptedSample('sphere',p,probe(710,check_contacts=False),probe)
        assert not s.check['status']
        state=WorldBatch([s],net,1)
        o=s.owner;ls=o.linesearch;assert ls is not None;o.linesearch=None
        be=state.backend;be.quadratic=True;state.rhs=list(be.baseline_rhs)
    h=state.hist
    def rollout(num):
        r=[state.force().square().mean().sqrt().item()]
        for i in range(num):
            pause_if_requested(torch.cuda.synchronize)
            ok,fin,post,pre=state.run([0],train=False)
            assert ok[0] and np.isfinite(post[0]),(i,probe.owner.integration.status.numpy(),post)
            assert pre[0]==r[-1]
            r.extend(post)
        return r
    warmup=[]
    for k in range(710,721):
        if k>710:
            advance_recorded_frame(s,k)
            s.check['frame']=k
        state.prepare([0],[])
        if k==720:break
        r=rollout(15)
        s.can_continue=state.commit([0])[0]
        assert s.can_continue
        err=np.abs(probe.world.positions()[n:]-body[k+1]).max()
        print(k,r[0],r[-1],float(err),h.log_scale.exp().flatten().tolist(),flush=True)
        warmup.append(r)
    rows=[]
    sparse=[torch.from_dlpack(x) for x in (o.assembly.data.metadata,o.assembly.data.coefficients)]
    saved=[x.clone() for x in sparse]
    rms=lambda x:float(x.square().mean().sqrt())
    from training.enjade_matrix import apply_cloth_matrix
    data=o.assembly.data
    rhs=be.baseline_rhs[0]
    residual=torch.from_dlpack(data.residual).view(-1,3)
    stats=torch.from_dlpack(ls.stats)
    soft=be.soft_steps[0];solver=be.solver_steps[0]
    print('shapes',rhs.shape,residual.shape,soft.shape,solver.shape)
    def recompute():
        residual.copy_(rhs-apply_cloth_matrix(data,solver))
    initial=state.force().clone()
    hh=[h.last_gradient,h.last_update,h.log_scale]
    start=[t.clone() for t in hh]
    torch.cuda.synchronize();area.park(False)
    def restore():
        area.park(True);torch._foreach_copy_(sparse,saved)
        for t,x in zip(hh,start):t.copy_(x)
        assert torch.equal(state.force(),initial)
    accepted=torch.empty_like(h.last_update)
    def search():
        recompute()
        ls()
        accepted.copy_(soft.index_select(0,state.idx)[None])
    error=rhs.new_zeros(())
    original_step=state.step
    def actual_step(train):
        old=be.trials[0].index_select(0,state.idx)
        original_step(train)
        error.copy_((be.trials[0].index_select(0,state.idx)-old-accepted[0]).abs().max())
        h.last_update.copy_(accepted)
    out={}
    def single(stage):
        o._reset_predictor(False);o.finish_outer();o.prepare_outer(0)
    be.advance=single
    for mode in ['baseline','ls_raw_history','ls_actual_history','pcg']:
        restore()
        r=[rms(initial)];alphas=[]
        state.capture=None;state.warm=0
        o.linesearch={'baseline':None,'ls_actual_history':search,'ls_raw_history':search,'pcg':ls}[mode]
        state.step=actual_step if mode=='ls_actual_history' else original_step
        def pcg_step():
            o.solve_outer()
            o.prepare_outer(0)
        for j in range(200):
            pause_if_requested(torch.cuda.synchronize)
            if mode=='pcg':
                if j<30:
                    o._reset_predictor(False);o.pcg.solve()
                    raw=soft.clone();orig=residual.clone()
                    ls();a=float(stats[0,0]);x=soft.clone()
                    soft.copy_(raw);search()
                    assert float(stats[0,0])==a and torch.equal(x,soft)
                    o.linesearch=None;o.finish_outer();o.prepare_outer(0);o.linesearch=ls
                elif j==30:
                    graph=torch.cuda.CUDAGraph()
                    stream=torch.cuda.Stream()
                    with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):pcg_step()
                    graph.replay()
                else:graph.replay()
                post=[rms(state.force())];ok=[state.valid(state.force()).item()]
            else:
                ok,fin,post,pre=state.run([0],train=False)
                assert abs(pre[0]-r[-1])<1e-6
            if not ok[0] or not np.isfinite(post[0]):print('failed',mode,j);break
            if mode=='ls_actual_history':assert error.item()<2e-7,error
            r.extend(post)
            if mode!='baseline':alphas.append(float(stats[0,0]))
        out[mode]=dict(r=r,alpha=alphas)
        print(mode,len(r)-1,[r[k] for k in [0,1,5,10,15,30,50,100,200] if k<len(r)],np.median(r[151:]),np.unique(alphas[:30],return_counts=True),flush=True)
        Path('ls/results.json').write_text(json.dumps(out))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
