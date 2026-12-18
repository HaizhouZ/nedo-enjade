import csv
from evaluate import *
from enjade import SimulationCfg

@torch.no_grad()
def measure():
    a=np.load('../fb_sphere/frame.npz')
    clip.state=a['q'],a['v'],a['y']
    cfg=SimulationCfg(dt=1/300,sweeps=50)
    cfg.solver.inner=100
    cfg.solver.linesearch=True
    cfg.solver.hybrid_dat_coordinates='auto'
    probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,
                material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),
                stiffness=p.stiffness,friction=p.friction,check_assembly=False,
                hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    sample=AcceptedSample('sphere',p,probe(720,check_contacts=False),probe)
    owner=sample.owner
    search=owner.linesearch
    assert search is not None and owner.pcg.inner==100
    net=LearnedOptimizer().cuda().eval()
    state=WorldBatch([sample],net,1)
    backend=state.backend
    backend.quadratic=True
    state.rhs=list(backend.baseline_rhs)
    def snapshot():
        dist=(backend.trials[0]-backend.anchors[0]).index_select(0,state.idx).norm(dim=1)
        force=state.force()
        return torch.stack([force.square().mean().sqrt(),dist.max(),dist.square().mean().sqrt(),
                            (dist>1e-6).sum(),state.valid(force)[0]])
    for mode in ['pcg','frozen','chain','pcg_no_ls']:
        owner.linesearch=search if mode=='pcg' else None
        if not mode.startswith('pcg'):
            net.load_state_dict(torch.load(weights(mode),map_location='cpu',weights_only=True)['network'])
        probe.prepare(720)
        state.prepare([0],[0])
        state.capture=None
        state.warm=0
        records=[snapshot()]
        for i in range(200):
            pause_if_requested(torch.cuda.synchronize)
            if mode.startswith('pcg'):
                owner.solve_outer()
                owner.prepare_outer(0)
            else:
                ok,_,_,_=state.run([0],train=False)
                assert ok[0]
            records.append(snapshot())
        values=torch.stack(records).cpu().numpy()
        assert np.isfinite(values).all() and values[:,4].all()
        np.savetxt(OUT/f'gap_{mode}.csv',values,delimiter=',',header='rhs_rms,max_gap_m,rms_gap_m,num_over_1um,valid')
        print(mode,values[[0,15,30,100,200],0],np.median(values[151:,0]),values[:,1:4].max(0),flush=True)
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        measure()
