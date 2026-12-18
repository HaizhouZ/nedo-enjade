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
    for j in range(1,31):
        pause_if_requested(torch.cuda.synchronize)
        f=state.force().clone()
        u,hn=net(gradient=-f,history=h,pinned=state.mask,graph=state.graph)
        trial=be.trials[0].clone();anchor=be.anchors[0].clone()
        torch.cuda.synchronize();area.park(False)
        torch._foreach_copy_(saved,sparse)
        def restore():
            area.park(True)
            torch._foreach_copy_(sparse,saved)
            assert torch.equal(f,state.force()) and torch.equal(be.trials[0],trial) and torch.equal(be.anchors[0],anchor)
        o._reset_predictor(False);o.pcg.solve()
        raw=be.soft_steps[0].clone()
        ls()
        pfull=be.soft_steps[0].clone()
        pvec=pfull.index_select(0,state.idx)[None]
        solver=be.solver_steps[0].clone()
        o.finish_outer();o.prepare_outer(0)
        native=state.force().clone()
        assert state.valid(native).item()
        ptrial=be.trials[0].clone()
        ratio=float(u.norm()/pvec.norm())
        row=dict(k=j,pre=rms(f),cos=float(torch.nn.functional.cosine_similarity(u.flatten(),pvec.flatten(),dim=0)),ratio=ratio,n_um=rms(u)*1e6,p_um=rms(pvec)*1e6,ls=float(pfull.norm()/raw.norm()),native=rms(native),solve_diff=rms(solver-pfull))
        row['raw_diff']=rms(raw-solver)
        row['raw_ratio']=float(u.norm()/solver.norm())
        row['scale_diff']=rms(pfull-raw*row['ls'])
        for name,v in [('both',pvec),('PP',pvec),('PN',pvec*ratio),('NP',u/ratio),('NNdual',u),('NN',u)]:
            pause_if_requested(torch.cuda.synchronize);restore()
            delta=u.new_zeros((1,len(trial),3)).index_copy_(1,state.idx,v)
            be.load_proposal(delta,torch.ones(1,device='cuda',dtype=torch.bool))
            if name=='both':be.solver_steps[0].copy_(solver)
            if name=='NNdual':be.solver_steps[0].copy_(delta[0]/row['ls'])
            be.advance(state.stage)
            post=state.force()
            assert state.valid(post).item(),(name,o.integration.status.numpy(),o.assembly.data.diagnostic.numpy(),row)
            row[name]=rms(post)
            if name=='both':
                row['trial_diff']=float((ptrial-be.trials[0]).abs().max())
                row['replay_error']=rms(post-native)/rms(native)
                assert row['trial_diff']<1e-7 and row['replay_error']<1e-4,row
        for t,x in zip((h.last_gradient,h.last_update,h.log_scale),(hn.last_gradient,hn.last_update,hn.log_scale)):t.copy_(x)
        rows.append(row)
        print(j,*[round(row[k],7) for k in ('cos','ratio','pre','NN','NP','PN','PP','native','ls','solve_diff','trial_diff','replay_error')],flush=True)
        Path('swap/'+sys.argv[1]+'.json').write_text(json.dumps(rows))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
