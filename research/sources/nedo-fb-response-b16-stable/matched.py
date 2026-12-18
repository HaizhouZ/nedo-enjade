"""Identical old and trained trials on the corrected SOC-FB backend.
Keep no-search results and native Armijo results separate. No PCG iterations.
"""
from pathlib import Path
import argparse,sys,math,gc,json,csv,os
import numpy as np
import torch
from training.nedo_fb import fb,validate
from training.nedo_fb.rotate import Sphere,xy,Physics,Probe,ShellMaterial,AcceptedSample
from training.nedo_fb.model import DualHead,LearnedOptimizer,load_eval
from training.nedo_fb.upstream.state import History
from training.nedo_fb.fixed_sampler import advance_recorded_frame
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.archive import load_calibrated, VARIANTS
from enjade import SimulationCfg
from native_trial import NativeSearch
from sphere60 import ResetSphere,ref,source
from training.nedo_fb.validate import trial_metrics
from report import save

class Reference(DualHead):
    """The original network using exactly the packed state layout of the new trainer."""
    def __init__(self):
        super().__init__()
        self.initial_scale=1.e-4
    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False):
        assert not trace and not self.training
        h=History(history[...,:3],history[...,3:6],
            torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale)))
        d,nxt=LearnedOptimizer.forward(self,gradient=gradient,history=h,pinned=pinned,graph=graph)
        self.next_scale=nxt.log_scale
        return d

def read(tag):
    if tag in VARIANTS:
        return load_calibrated(ref.parent/'weights_500000.pt',tag)
    if tag=='old':
        net=Reference().cuda()
        net.load_state_dict(torch.load(ref.parent/'weights_500000.pt',map_location='cpu',weights_only=True)['network'],strict=True)
        return net.eval(),500000
    return load_eval(Path('corrected/run')/f'weights_{int(tag):06d}.pt')

def holdout(net,step,dest):
    validate.load_eval=lambda path,legacy=False:(net,step)
    for seed in (317,7421,2511):
        f=dest/f'holdout_{seed}.json'
        if not f.exists():validate.evaluate(None,f,seed=seed)

def prepare(net,ls,continuous,*,training_probe=False):
    assert net.training==training_probe and not (training_probe and (ls or continuous))
    area=fb.Area()
    clip=(Sphere if continuous else ResetSphere)(ref,600)
    if not continuous:clip.traj=np.load('../contact3/rollout/PCG5x8_settled.npz')['q']
    mat=ShellMaterial(thickness=.001,young=52000.,density=400.,bending_modulus=.003*1.1/50)
    p=Physics(300.,.001,.0005,.0001,.0005,52000.,400.,mat.bending_modulus*12*(1.-.3**2)/(52000.*1.e-9),.6,100.)
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=8
    cfg.solver.linesearch=ls
    cfg.solver.hybrid_dat_coordinates='auto'
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=mat,stiffness=p.stiffness,
            friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
        sample=AcceptedSample('sphere',p,{'frame':601},probe)
        w=fb.WorldBatch([sample],net,1)
    o=probe.owner
    def no_pcg(*a,**k):raise AssertionError('PCG entered NeDO')
    o.pcg.solve=no_pcg
    if ls:
        native=NativeSearch(o,probe)
        load=w.backend.load_proposal
        def apply(full,enabled):
            # Preserve geometry guards and feed exactly the same accepted step
            # to the collision operator, recovery, and the trial history.
            d=native(full)
            full.copy_(d)
            load(full,enabled)
        w.backend.load_proposal=apply
        w.search=native
    else:
        assert o.linesearch is None
        if not training_probe:
            o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=no_pcg
    return area,clip,sample,w

def metrics(w,ls):
    z=trial_metrics(w)
    if hasattr(w,"retry_count"):z['restarts_total']=int(w.retry_count[0])
    if ls:z['alpha']=float(w.search.stats[0,0])
    if z['valid']:z['step_m']=float(w.hist[0,:,3:6].square().sum(-1).mean().sqrt())
    return z

def fixed(net,ls,dest,*,accepted_scale=False):
    area,clip,sample,w=prepare(net,ls,False)
    assert ls or not accepted_scale
    w.accepted_scale=accepted_scale
    rows=[]
    initial=np.load(source)['initial']
    for index,k in enumerate(range(605,1201,10)):
        sample.probe.prepare(k)
        w.prepare([0],[0])
        err=float(np.abs(initial[index]-w.backend.trials[0][:w.n].cpu().numpy()).max())
        assert err<1.e-6,(k,err)
        for t in range(1,16):
            ok=w.run([0],train=False)[0][0]
            if not ok or t in (1,5,10,15):
                record=metrics(w,ls)
                rows.append(dict(frame=k,outer=t,max_init_error_m=err,**record))
                if not record['valid']:break
    return dict(records=rows,complete=sum(x['outer']==15 and x['valid'] for x in rows))

def continuous(net,ls,dest,*,accepted_scale=False):
    area,clip,sample,w=prepare(net,ls,True)
    assert ls or not accepted_scale
    w.accepted_scale=accepted_scale
    pos=xy(clip.q[:w.n]); angle=np.zeros(5)
    rows=[]
    for k in range(601,1201):
        if k==601:sample.probe.prepare(k)
        else:
            advance_recorded_frame(sample,k)
            sample.check['frame']=k
        w.prepare([0],[0] if k==601 else [])
        for t in range(1,16):
            ok=w.run([0],train=False)[0][0]
            if not ok:break
        row=dict(frame=k,outer=t,**metrics(w,ls));rows.append(row)
        if not row['valid']:break
        trial=w.backend.trials[0][:w.n].cpu().numpy()
        phase=np.angle((xy(trial)*pos.conj()).sum(1))
        angle=np.unwrap(np.stack((angle,phase)),axis=0)[-1]
        row.update(angle_deg=float(np.rad2deg(angle).mean()),layers_deg=np.rad2deg(angle).tolist())
        sample.can_continue=w.commit([0])[0]
        if not sample.can_continue:
            row.update(valid=False,error='invalid commit')
            break
        if k%100==0:print(k,row['angle_deg'],row['force_rms_N'],flush=True)
    if ls:w.search.report()
    return dict(records=rows,complete=sum(x['valid'] for x in rows))

@torch.no_grad()
def run(tag,tests):
    net,step=read(tag)
    dest=Path('corrected/matched')/tag
    dest.mkdir(exist_ok=True,parents=True)
    for task in tests:
        if task=='held':
            holdout(net,step,dest)
            continue
        name=dest/(task+'.json')
        if name.is_file():continue
        ls=task.endswith('_ls')
        case=continuous if task.startswith('long') else fixed
        print('start',tag,task,flush=True)
        result=case(net,ls,dest)
        result.update(step=step,model=tag,search=ls,version=CONFIG.version)
        tmp=name.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.replace(name)
        print('finished',tag,task,result['complete'],result['records'][-1],flush=True)
        torch.cuda.synchronize()
        gc.collect()

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((5<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        run(sys.argv[1],sys.argv[2:])
