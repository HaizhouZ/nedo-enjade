"""Original NeDO network and old SOC-FB recovery with native search, on archived starts."""
from pathlib import Path
import os,sys,math,csv,json
import numpy as np, torch
import fb,arena
from fb import gpu
from sphere import clip,p,th,E,D,z,x,n,zup,body
from enjade import SimulationCfg,ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from nedo.nn.network import LearnedOptimizer
import nedo.nn.network as nn
from ls_fast import NativeSearch
out=Path(os.environ['OUT'])
def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)
@torch.no_grad()
def go(mode,ck,note,params,scope):
    named=note.removeprefix("named_") if note.startswith("named_") else None
    plane=mode=='plane'
    zz=np.load('full.npz')
    bodies=zup(zz['body'])
    end=n+2948
    if plane:
        from plane_variant import setup,check,end
        bodies=setup(bodies)
    seed=np.load('settled.npz')
    saved=np.load(Path(os.environ['ROTREF'])/'PCG5x8_settled.npz')['q']
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    w,o=probe.world,probe.owner
    w.set_kinematics(seed['q'][:end].copy(),seed['v'][:end].copy());w.set_targets(np.concatenate([x,bodies[601]]))
    view=torch.from_dlpack
    status=view(o.integration.status);diag=view(o.assembly.data.diagnostic)
    trial=view(o.integration.trial).view(-1,3)
    net=LearnedOptimizer().cuda().eval()
    ref=torch.load('../weights_'+ck+'.pt',map_location='cpu',weights_only=True)['network']
    net.load_state_dict(ref,strict=True)
    if named:
        from tune import calibrated
        scope.enter_context(calibrated(net,named))
        params=[named]
    state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
    state.search=NativeSearch(o,probe)
    old=state.backend.evaluate_native
    def refresh(owner,*,first,refresh=True):
        if refresh:owner.refresh_outer(first)
        old(owner,first=first,refresh=False)
    state.backend.evaluate_native=refresh
    op=state.local.contacts[o]
    # Mutable constants for one CUDA graph across calibrations.
    div,T=torch.ones((),device='cuda'),torch.full((),10.,device='cuda')
    def channels(raw,h,mask,rms,scale):
        def feature(v):return T*torch.tanh((v/rms)/div/T)
        return torch.cat((feature(raw),feature(h.last_gradient.masked_fill(mask,0.)),nn.soft_clip(h.last_update.masked_fill(mask,0.)/scale)),-1)
    if note.startswith("rms"):
        from normalize import features
        robust=float(os.environ.get('ROBUST',0.))
        memory=torch.ones((),device="cuda")
        def channels(raw,h,mask,rms,scale):
            return features(raw,h,mask,rms,scale*memory,div,T,robust)
    if not named:nn.feature_channels=channels
    def reset(k):
        X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
        clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
        probe.prepare(k)
        state.prepare([0],[0])
    def step():
        i=2141
        g=-state.force()
        f,_=nn.node_features(gradient=g,history=state.hist,pinned=state.mask)
        if hasattr(net,'_response_constants'):
            from response import inputs
            f=inputs(g,state.hist,state.mask[None,:,None],nn.free_rms(g,state.mask),state.hist.log_scale.exp(),net._response_constants[0],tail=net._response_tail)
        before=trial[i].clone()
        state.step(False)
        valid=(status[0,2]==0)&(~diag.any())&state.result[0].bool()
        r=op.rhs[:n]
        norm2=r.square().sum(-1)
        op.apply(op.g,op.eq_seed,3)
        alpha=state.search.stats[0,0]
        scale=state.hist.log_scale.exp()[0,0,2]
        dz=trial[i,2]-before[2]
        return torch.stack([valid.float(),norm2.mean().sqrt(),r.sum(0).norm(),op.metric.sum(),
                (norm2*(trial[:n,2]<.005)).mean().sqrt(),norm2.max().sqrt(),
                -g[0,i,2],f[0,i,2],f[0,i,5],alpha,scale*1000,dz*1000,trial[i,2]*1000,
                r[i,2],r[i].norm(),state.hist.last_update.square().sum(-1).mean().sqrt()*1000,status[0,2].float()])
    reset(605);step();step()
    graph=torch.cuda.CUDAGraph()
    with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):q=step()
    fields='valid force net soc floor_rms max_force in_z feature last_feature alpha scale_mm dz_mm z_mm out_z out_norm moved_mm status'.split()
    rows=[]
    for setting in params:
        # gain, soft_clip temperature, direction temperature, initial scale multiplier and controller temperature
        if not named:
            a,b,c,d,u,*mem=map(float,setting.split(','))
            if note.startswith("rms"):memory.fill_(mem[0] if mem else 1.)
            net.load_state_dict(ref,strict=True);div.fill_(a);T.fill_(b)
            for layer,temp in ((net.direction_head[-1],c),(net.scale_head[-1],u)):
                layer.weight.div_(temp);layer.bias.div_(temp)
            net.initial_scale=1e-4*d
        active=[]
        for fr in range(605,1201,int(os.getenv("STRIDE",10))):
            reset(fr)
            for j in range(1,16):
                graph.replay()
                v=q.tolist()
                row=dict(config=setting,frame=fr,t=j,**dict(zip(fields,v)))
                rows.append(row)
                if not v[0]:break
                if j==15:active.append(row)
        save(out/'data'/f'{mode}_{ck}_{note}.csv',rows)
        a805=next((v for v in active if v['frame']==805),{})
        print(mode,setting,len(active),'all rms,net,SOC,floor, .9 rms, 805 point N and z mm',
            *[float('%.5g'%np.median([v[t] for v in active])) for t in ('force','net','soc','floor_rms') if active],
            round(np.percentile([v['force'] for v in active],90),6) if active else None,
            a805.get('out_norm'),a805.get('z_mm'),flush=True)
if __name__=='__main__':
    import contextlib
    st=torch.cuda.Stream()
    with contextlib.ExitStack() as scope,torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):
        go(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4:],scope)
