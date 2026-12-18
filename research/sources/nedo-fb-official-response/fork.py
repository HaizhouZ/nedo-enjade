"""Compare one step on the same old states, preserving line search for the prefix.
The final step runs either the actual training objective or the native search.
No optimizer changes here. Save training cotangents for the separate optimizer audit.
"""
from pathlib import Path
from contextlib import ExitStack
import numpy as np, torch, os
import fb,soc,arena
from fb import gpu
from calibration import (clip,p,th,E,D,x,n,zup,Probe,SimulationCfg,ShellMaterial,
                         AcceptedSample,NativeSearch,LearnedOptimizer,save)
from tune import calibrated
out=Path(os.environ['OUT'])
def main():
    assert soc.Operator.requires_full_refresh
    bodies=zup(np.load('full.npz')['body'])
    seed=np.load('settled.npz')
    saved=np.load(Path(os.environ['ROTREF'])/'PCG5x8_settled.npz')['q']
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    w,o=probe.world,probe.owner
    w.set_kinematics(seed['q'].copy(),seed['v'].copy());w.set_targets(np.concatenate([x,bodies[601]]))
    ref=torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network']
    net=LearnedOptimizer().cuda().train()
    net.load_state_dict(ref,strict=True)
    state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
    state.search=NativeSearch(o,probe)
    op=state.local.contacts[o]
    # Search already assembled the same pretrial matrix. Never assemble twice.
    from training.enjade_matrix import apply_cloth_matrix_views
    before=state.local.before_trial
    def score_from_search(world,full):
        ok=(state.diag[0]==0).all().int().reshape(1)
        ad=apply_cloth_matrix_views(state.search.views,full[0],ok)
        q,g=soc.natural_increment(full[0,:n],ad[:n],state.force()[0])
        state.local.frozen[o]=(q,g,ok)
    def reset(k):
        X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
        clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
        probe.prepare(k);state.prepare([0],[0])
    packet=torch.empty((n,18),device='cuda')
    tap={}
    def record(_,args,ret):tap['proposed']=ret[0].detach()
    handle=net.register_forward_hook(record)
    def measure(training):
        pre=-state.force()[0]
        packet[:,:3].copy_(pre)
        packet[:,3:6].copy_(state.hist.last_gradient[0])
        packet[:,6:9].copy_(state.hist.last_update[0])
        packet[:,9:12].copy_(state.hist.log_scale[0])
        state.local.before_trial=before if training else score_from_search
        with torch.set_grad_enabled(training):
            state.step(training)
        q,r,_=state.local.frozen[o]
        op.apply(op.g,op.eq_seed,3)
        residual=op.rhs[:n]
        packet[:,12:15].copy_(r+op.g[:n])
        packet[:,15:18].copy_(tap['proposed'][0])
        j=pre.abs().flatten().argmax().reshape(1)
        norm=lambda a:a.double().square().sum().sqrt().float()
        peak=lambda a:a.flatten().index_select(0,j)[0]
        ok=state.result[0]*state.result[1]
        soc_term=op.metric.sum()
        if training:
            ok=ok*state.result[2]
            mismatch=(q+soc_term-state.contact_objective[0]).abs()
        else:mismatch=ok*0.
        alpha=ok if training else state.search.stats[0,0]
        d=state.hist.last_update[0]
        return torch.stack([ok,alpha,norm(residual)/n**.5,norm(residual.sum(0)),q,soc_term,q+soc_term,
            peak(pre),peak(d),peak(residual),norm(d),mismatch])
    fields='ok alpha force net q soc merit g_peak d_peak residual_peak norm_d mismatch'.split()
    def capture(train):
        graph=torch.cuda.CUDAGraph()
        with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            rec=measure(train)
        return graph,rec
    reset(605)
    for stage in [False,False,True,True]:
        print('warm',stage,measure(stage).tolist(),state.status[0].item(),state.diag[0].tolist(),flush=True)
    prefix,v=capture(False)
    records=[]
    opts=['baseline','leaky6','tail6']
    variants={}
    for tag in opts:
        with calibrated(net,tag):
            variants[tag]=(capture(True),capture(False))
    # Same storage set as Area.park, copied entirely on-device. Also save all
    # persistent Torch tensors that live outside the enjade allocator.
    size=(16<<30)-area.left
    assert size < (4<<30)
    stores=[(addr,torch.empty(count,device='cuda',dtype=torch.uint8))
            for addr,count in [(arena.chunks[0].address,size)]+area.saved if count]
    tensors=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,
              *state.rhs,op.B,op.old,op.keys,op.pb,op.po,op.live,op.rhs,op.g,
              op.eq_seed,op.metric,*state.backend.enabled]
    extra=[(a,torch.empty_like(a)) for a in tensors]
    def transfer(restore):
        st=torch.cuda.current_stream().cuda_stream
        for addr,buf in stores:
            src,dst=(buf.data_ptr(),addr) if restore else (addr,buf.data_ptr())
            gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,buf.numel(),
                      arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,st)
        for src,dst in extra:
            if restore:src.copy_(dst)
            else:dst.copy_(src)
    print('snapshot MiB',size/2**20,flush=True)
    bank={tag:[] for tag in opts};coords=[]
    for k in range(605,1201,10):
        reset(k)
        for t in range(1,16):
            if t in (5,10,15):
                transfer(False)
                coords.append((k,t))
                for tag in opts:
                    for mode,(graph,rec) in zip(('train','search'),variants[tag]):
                        transfer(True)
                        graph.replay()
                        values=rec.tolist()
                        assert values[0]==1. and np.isfinite(values).all(),(tag,k,t,mode,values)
                        row=dict(tag=tag,mode=mode,frame=k,t=t,**dict(zip(fields,values)))
                        records.append(row)
                        z=packet.cpu()
                        if mode=='train':
                            bank[tag].append(z)
                        torch.testing.assert_close(z[:,:12],bank['baseline'][-1][:,:12],atol=0.,rtol=0.)
                        torch.testing.assert_close(z[:,15:],bank[tag][-1][:,15:],atol=0.,rtol=0.)
                transfer(True)
            prefix.replay()
            assert v[0].item()==1.,(k,t)
            if t in (5,10,15):
                ctrl=records[-2*len(opts)+1]
                ctrl['repeat_force_delta']=abs(v[2].item()-ctrl['force'])
                ctrl['repeat_net_delta']=abs(v[3].item()-ctrl['net'])
                ctrl['repeat_alpha_delta']=abs(v[1].item()-ctrl['alpha'])
        if k%100==95:print(k,'matched',len(coords),flush=True)
    for tag in opts:
        torch.save(dict(steps=torch.stack(bank[tag]),coords=coords,edges=state.edges.cpu(),mask=state.mask.cpu()),out/'data'/f'fork_{tag}.pt')
    for row in records:
        for key in ('repeat_force_delta','repeat_net_delta','repeat_alpha_delta'):
            row.setdefault(key,'')
    save(out/'data/fork.csv',records)
    print('verified bitwise matched input & history for',len(coords),'states',flush=True)
    handle.remove()
if __name__=='__main__':
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):
        main()
