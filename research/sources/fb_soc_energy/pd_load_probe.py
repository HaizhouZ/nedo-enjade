"""Cross the two archived trajectories with NeDO and native PCG, resetting solver history."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from evaluate import AcceptedSample, LearnedOptimizer, fb, gpu, pause_if_requested, Probe, clip, p, th, E, D, ShellMaterial
from sphere import x,n,zup
from enjade import SimulationCfg
from bulk import Free
from ls_fast import NativeSearch
from primal_dual import ResidualOperator
import arena

out=Path('primal_dual_500k')
frames=(605,685,805,905,995)
view=torch.from_dlpack
def forces(o,trial,free):
    h=o.contact.history
    count=int(view(o.integration.status)[0,1])
    rows=view(h.rows)[0,:count].long()
    rows=rows[rows>=0]
    packet=view(o.assembly.contact_inputs)[0,rows]
    ids=packet[:,:4].contiguous().view(torch.int32).long()
    w=packet[:,4:8].double()
    st=view(h.state)[0,rows].double()
    normal=st[:,4:7]
    lam=st[:,:3]
    load=(normal*lam).sum(1)
    hi=torch.where(w!=0,ids,-1).amax(1)
    sphere=(hi>=n)&(hi<n+2562)&(load>1e-8)
    v=(ids>=0)&(ids<n)&(w!=0)
    free()
    R=-free.r[:n].double().clone()
    R.index_add_(0,ids[v],(w[:,:,None]*lam[:,None])[v])
    rot=torch.stack((-trial[:n,1],trial[:n,0],trial[:n,2]*0),1)
    relative=(w[:,:,None]*trial[ids.clamp_min(0)].double()).sum(1)
    gap=(relative*normal).sum(1)-view(h.data)[0,15,rows]
    return R, [load[sphere].sum(),sphere.sum(), R.norm()/n**.5, (R*rot).sum(), R.sum(0)[2],
               ((-gap[sphere])*load[sphere]).sum()*1000/load[sphere].sum().clamp_min(1e-20)]
def run(model):
    pcg=model in ('pcg','handoff')
    cfg=SimulationCfg(dt=1/300,sweeps=5 if model=='handoff' else 1)
    cfg.solver.inner=100 if pcg else 8
    cfg.solver.linesearch=True
    cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    o=probe.owner
    trial=view(o.integration.trial).view(-1,3)
    body=zup(np.load('../long_fb/full.npz')['body'])
    seed=np.load('rollout/settled.npz')
    probe.world.set_kinematics(seed['q'],seed['v'])
    probe.world.set_targets(np.concatenate([x,body[601]]))
    if pcg:
        free=Free(o)
        def step():
            o.solve_outer()
            o.prepare_outer(0)
    else:
        net=LearnedOptimizer().cuda().eval()
        folder=out if model in ('pd','kick','grad') else Path('train')
        net.load_state_dict(torch.load(folder/'weights_500000.pt',map_location='cpu',weights_only=True)['network'])
        fb.Operator=ResidualOperator
        state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
        state.search=NativeSearch(o,probe)
        native=state.backend.evaluate_native
        def refresh(owner,*,first,refresh=True):
            if refresh: owner.refresh_outer(first)
            native(owner,first=first,refresh=False)
        state.backend.evaluate_native=refresh
        op=state.local.contacts[o]
        free=op.free
        def step():
            state.step(False)
    if model=='handoff':
        saved=np.load(out/'fbpd500_settled.npz')['q']
        k=905
        X=np.concatenate([saved[k-2],body[k-1]])
        Y=np.concatenate([saved[k-3],body[k-2]])
        probe.world.set_kinematics(X,(X-Y)*300)
        probe.world.set_targets(np.concatenate([x,body[k]]))
        import importlib.util
        spec=importlib.util.spec_from_file_location('pcg_meter',Path('../contact3/slip_diag.py'))
        meter_module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(meter_module)
        meter=meter_module.Meter(o,61,5)
        probe.sim.enable_graph()
        with (out/'handoff.csv').open('w',buffering=1) as file:
            wr=csv.writer(file);wr.writerow('frame load_N mean_z_m'.split())
            for fr in range(k,k+61):
                pause_if_requested(torch.cuda.synchronize)
                probe.world.set_targets(np.concatenate([x,body[fr]]))
                view(o.integration.status)[:,2:].zero_()
                probe.sim.graph.replay()
                assert int(meter.i)==(fr-k+1)*5
                assert not view(o.integration.status)[0,2] and not view(o.assembly.data.diagnostic).any()
                wr.writerow([fr,float(meter.data[fr-k,-1,0,1]),float((trial[:n,2]*meter.mass).sum()/meter.mass.sum())])
        return
    if model=='grad':
        from pd_mode_grad import inspect
        inspect(state,probe,body,np.load(out/'fbpd500_settled.npz')['q'],frames)
        return
    if model=='kick':
        saved=np.load(out/'fbpd500_settled.npz')['q']
        from pd_kick import evaluate_correction
        evaluate_correction(state,probe,body,saved)
        return
    with (out/f'load_probe_{model}.csv').open('w',buffering=1) as handle:
        wr=csv.writer(handle)
        wr.writerow('trajectory frame outer load_N active rms_N torque_Nm net_z_N load_weighted_negative_gap_mm alpha step_um dyn_loss soc_J'.split())
        for tag,path in [('pcg','rollout/PCG5x8_settled.npz'),('pd',out/'fbpd500_settled.npz')]:
            saved=np.load(path)['q']
            for k in frames:
                pause_if_requested(torch.cuda.synchronize)
                X=np.concatenate([saved[k-2],body[k-1]]);Y=np.concatenate([saved[k-3],body[k-2]])
                clip.state=X,(X-Y)*300,np.concatenate([x,body[k]])
                if pcg:view(o.pcg.history).zero_()
                probe.prepare(k)
                if not pcg:state.prepare([0],[0])
                for j in range(1,(5 if pcg else 15)+1):
                    before=trial[:n].clone()
                    step()
                    assert not view(o.integration.status)[0,2] and not view(o.assembly.data.diagnostic).any() and (pcg or state.result[0])
                    R,vals=forces(o,trial,free)
                    if not pcg:
                        q,g,dyn,a,b,r=state.local.score(state,state.force())
                        torch.testing.assert_close(-r[0].double(),R,atol=.0003,rtol=.0002)
                    line=o.linesearch if pcg else state.search.line
                    wr.writerow([tag,k,j,*[float(v) for v in vals],float(view(line.stats)[0,0]),float((trial[:n]-before).norm()/n**.5)*1e6,.5*float(R.square().sum()),'' if pcg else float(a+b)])
                print(model,tag,k,flush=True)
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.no_grad(),torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
        run(sys.argv[1])
