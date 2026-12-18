"""Run the legacy natural + SOC training backward. No optimizer, no line search or parameter updates."""
from pathlib import Path
import os, sys, csv
import numpy as np
import torch
import fb, arena, soc
from fb import gpu
from calibration import clip,p,th,E,D,z,x,n,zup,SimulationCfg,ShellMaterial,Probe,AcceptedSample,save
from nedo.nn.network import LearnedOptimizer
from tune import calibrated
out=Path(os.environ['OUT'])

def run(ck, names):
    assert hasattr(soc,'natural_increment') and fb.Operator is soc.Operator
    print('training source',fb.__file__,soc.__file__,flush=True)
    bodies=zup(np.load('full.npz')['body'])
    seed=np.load('settled.npz')
    saved=np.load(Path(os.environ['ROTREF'])/'PCG5x8_settled.npz')['q']
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=8;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    w,o=probe.world,probe.owner
    w.set_kinematics(seed['q'].copy(),seed['v'].copy());w.set_targets(np.concatenate([x,bodies[601]]))
    net=LearnedOptimizer().cuda().train()
    ref=torch.load('../weights_'+ck+'.pt',map_location='cpu',weights_only=True)['network']
    net.load_state_dict(ref,strict=True)
    state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
    assert not hasattr(state,'search')
    def reset(k):
        X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
        clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
        probe.prepare(k)
        state.prepare([0],[0])
    # Store the actual training cotangent and the two true gradients at the head logits.
    tap={}
    def hook(key):
        def f(module,inputs,output):
            y=output[0] if key=='d' else output
            tap[key]=y.detach()
            def record(v):
                tap[key+'g']=v.detach()
            y.register_hook(record)
        return f
    handles=[m.register_forward_hook(hook(k)) for k,m in [('d',net),('u',net.direction_head[-1]),('s',net.scale_head[-1])]]
    def step():
        raw=state.force().clone()
        if hasattr(net,'_response_constants'):
            from response import cold_start
            cold=cold_start(state.hist).reshape(())
        state.step(True)
        u=tap['u'].tanh()
        slope=1-u.square()
        if hasattr(net,'_response_constants'):
            temp=net._response_constants[1]
            slope=torch.where(cold,(1.-(tap['u']/temp).tanh().square())/temp,slope)
            if net._response_activation=='tangent':
                slope=(1.-u.square()).clamp_min(.03)
            if net._response_activation=='leaky':
                slope=.97*(1.-u.square())+.03
            if net._response_activation=='algebraic':
                slope=(1.+tap['u'].square()).pow(-1.5)
        sg=tap['dg']*state.hist.log_scale.exp()
        dg=sg[0]/sg.norm().clamp_min(1e-30)
        sub=tap['ug']
        idx=raw.abs().flatten().argmax().reshape(1)
        def peak(a):return a.flatten().index_select(0,idx)[0]
        norm=tap['dg'].norm()
        ok=state.result[0]*state.result[1]*state.result[2]
        return torch.stack([ok,norm,(dg.square()*(slope<.02)).sum(),sub.norm(),tap['sg'].norm(),
                            peak(slope),peak(dg).abs(),peak(sub).abs(),peak(raw).abs(),
                            (sub-slope*dg).abs().max(),net.direction_head[-1].weight.grad.norm(),
                            net.scale_head[-1].weight.grad.norm(),state.force()[0].norm(dim=1).square().mean().sqrt(),
                            state.force()[0].sum(0).norm(),state.diagnostics[2]+state.diagnostics[3]])
    fields='valid seed_norm grad_sat_mass vjp_direction vjp_scale peak_slope incoming_peak logit_peak peak_N mismatch weight_direction weight_scale force net soc'.split()
    for name in names:
        rows=[]
        with calibrated(net,name):
            reset(605);step();step()
            graph=torch.cuda.CUDAGraph()
            with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                record=step()
            for fr in range(605,1201,10):
                reset(fr)
                for j in range(1,16):
                    graph.replay()
                    v=record.tolist()
                    row=dict(frame=fr,t=j,**dict(zip(fields,v)))
                    rows.append(row)
                    if not v[0]:break
                    assert np.isfinite(v).all() and row['mismatch']<1.e-5, row
            del graph
        assert all(torch.equal(v.cpu(),ref[k]) for k,v in net.state_dict().items())
        save(out/'data'/f'train_{ck}_{name}.csv',rows)
        good=[a for a in rows if a['valid']]
        for j in (1,5,10,15):
            v=[a for a in good if a['t']==j]
            print(ck,name,j,len(v),*[float('%.5g'%np.median([a[f] for a in v])) for f in ['grad_sat_mass','vjp_direction','peak_slope','force','net','soc'] if v],flush=True)
    for handle in handles:handle.remove()
if __name__=='__main__':
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):
        run(sys.argv[1],sys.argv[2:])
