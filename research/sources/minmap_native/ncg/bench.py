"""Standalone PR+ and frozen-network comparisons on the 60 held-out trial states."""
from evaluate import *
from sphere import z,q,v,x,n,zup
from enjade import SimulationCfg
import csv,arena
from training.enjade_dual_training import NativeDualTraining
from bulk_energy import ClothBulkEnergy
from curvature import Quadratic

out=Path(__file__).resolve().parent
src=np.load('../long_fb/full.npz')
bodies=zup(src['body'])
saved=np.load('rollout/PCG5x8_settled.npz')['q']
old=np.load('../nedo-fb-natural-schur-soc-500k/run/rotation/sweep400_500/dist/pcg.npz')
view=torch.from_dlpack

def dot(u,v):
    return (u*v).sum(dtype=torch.float64)

@torch.no_grad()
def run(mode):
    assert mode in ('sd','pr','diag','dpr','net','cal','netpr','restart','drestart')
    jac=mode in ('diag','dpr','drestart')
    neural=mode in ('net','cal','netpr')
    use_pr=mode in ('pr','dpr','netpr','restart','drestart')
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=8
    cfg.solver.linesearch=False
    cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    w,o=probe.world,probe.owner
    seed=np.load('rollout/settled.npz')
    w.set_kinematics(seed['q'],seed['v'])
    w.set_targets(np.concatenate([x,bodies[601]]))
    status,diag=map(view,(o.integration.status,o.assembly.data.diagnostic))
    trial=view(o.integration.trial).view(-1,3)
    h=o.contact.history
    if neural:
        net=LearnedOptimizer().cuda().eval()
        net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
        state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
        be=state.backend
    else:
        be=NativeDualTraining([o],energy_diagonal=jac,quadratic=False)
    rhs=be.outputs[o][:n]
    free=ClothBulkEnergy(o,trial,n)
    quad=Quadratic(o,free)
    prev=torch.zeros_like(rhs)
    direction=torch.zeros_like(rhs)
    rzprev=torch.zeros((),device='cuda',dtype=torch.float64)
    proposal=torch.zeros_like(trial)
    ok=torch.ones((),device='cuda',dtype=torch.bool)
    counters=torch.zeros(6,device='cuda',dtype=torch.float64)
    def reset(k):
        X=np.concatenate([saved[k-2],bodies[k-1]])
        Y=np.concatenate([saved[k-3],bodies[k-2]])
        clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
        probe.prepare(k)
        if neural:state.prepare([0],[0])
        else:be.evaluate_native(o,first=1,refresh=False)
        prev.zero_();direction.zero_();rzprev.zero_();ok.fill_(True);counters.zero_()
    def step():
        if mode=='net':
            state.step(False)
            ok.logical_and_(state.result[0].bool())
            return
        r=rhs
        if neural:
            update,hist=net(gradient=-r[None],history=state.hist,pinned=state.mask,graph=state.graph)
            z=update[0]
        elif jac:
            diagH=be.energy_diagonals[0][:n]
            ok.logical_and_((diagH>0).all())
            z=r/diagH.clamp_min(1e-30)
        else:z=r
        rz=dot(r,z)
        if mode=='netpr':
            z=torch.where(rz>0,z,-z)
            rz=rz.abs()
        beta=torch.zeros_like(rz)
        if use_pr:
            beta=torch.where(rzprev>0,dot(z,r-prev)/rzprev.clamp_min(1.e-30),0.).clamp_min(0.)
            # Powell restart tests how much orthogonality remains after the actual nonlinear update.
            if mode in ('restart','drestart'):
                beta=torch.where(dot(z,prev).abs()>=.2*rz,0.,beta)
            numerator=rz+beta*dot(r,direction)
            beta=torch.where(numerator>0,beta,0.)
            search=z+beta*direction
            prev.copy_(r);direction.copy_(search);rzprev.copy_(rz)
            num=dot(r,search)
        else:search=z;num=rz
        den=quad(search)
        zero=rz==0
        valid=((den>0)|zero)&torch.isfinite(den)&torch.isfinite(num)
        alpha=torch.where(valid&~zero,num/torch.where(den>0,den,1.),0.)
        d=alpha*search
        ok.logical_and_(valid & torch.isfinite(d).all())
        proposal[:n].copy_(torch.where(ok,d,0.))
        if neural:
            state.hist.last_gradient.copy_(hist.last_gradient)
            state.hist.last_update.copy_(d[None])
            if mode=='cal':
                # Absorb the common multiplier into physical scale, keeping the signed action.
                state.hist.log_scale.copy_((hist.log_scale+alpha.abs().clamp_min(1.e-30).log()).clamp_min(-20))
            else:
                state.hist.log_scale.copy_(torch.maximum(hist.log_scale,d.abs().amax(0).clamp_min(1e-30).log()))
        counters.copy_(torch.stack([alpha,beta,num,den,rz,dot(d,d)]))
        be.load_proposal(proposal[None],ok[None])
        be.advance(lambda fn:fn(o))
        ok.logical_and_((status[0,2]==0)&(diag==0).all())
    def residual():
        free.force_only()
        rows=view(h.rows)[0,:int(status[0,1])].long()
        rows=rows[rows>=0]
        pkt=view(o.assembly.contact_inputs)[0,rows]
        ids=pkt[:,:4].contiguous().view(torch.int32).long()
        wt=pkt[:,4:8].double()
        lam=view(h.state)[0,rows,:3].double()
        active=(ids>=0)&(ids<n)&(wt!=0)
        a=-free.r[:n].double()
        a.index_add_(0,ids[active],(wt[:,:,None]*lam[:,None])[active])
        return [float(a.norm()/n**.5*1000),float(a.sum(0).norm()),float(rhs.norm()/n**.5*1000)]
    reset(605);step();step()
    graph=torch.cuda.CUDAGraph()
    with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
    for k in range(605,665,10):
        reset(k)
        for _ in range(15):graph.replay()
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    with open(out/f'{mode}.csv','w',buffering=1) as fp,open(out/f'{mode}_time.csv','w',buffering=1) as ft:
        wr=csv.writer(fp);tw=csv.writer(ft)
        wr.writerow('frame j valid mN net_N rhs_mN alpha beta pTr pHp rz dxsq'.split())
        tw.writerow('frame valid15 ms5 ms10 ms15 ms50'.split())
        for i,k in enumerate(range(605,1201,10)):
            reset(k)
            np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
            ev[0].record()
            for j in range(1,16):
                graph.replay()
                if j%5==0:ev[j//5].record()
            ev[3].synchronize()
            v=int(ok.item() and not status[0,2].item() and not diag.any().item())
            for _ in range(35):graph.replay()
            ev[4].record();ev[4].synchronize()
            tw.writerow([k,v,*[ev[0].elapsed_time(a) for a in ev[1:4]],ev[0].elapsed_time(ev[3])+ev[3].elapsed_time(ev[4])])
            reset(k)
            for j in range(1,51):
                graph.replay()
                if not ok.item() or status[0,2].item() or diag.any().item():
                    wr.writerow([k,j,0,*([float('nan')]*3),*counters.tolist()])
                    print('invalid',mode,k,j,status.tolist(),diag.tolist(),counters.tolist(),flush=True)
                    break
                if j<=5 or j in (10,15,20,30,40,50):
                    wr.writerow([k,j,1,*residual(),*counters.tolist()])
            if i%15==0:print(mode,k,flush=True)
    print(mode,'done',flush=True)

if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
