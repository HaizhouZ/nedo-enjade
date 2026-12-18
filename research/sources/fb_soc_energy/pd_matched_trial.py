"""Branch one NeDO outer from a saved native/DAT and network state."""
import json
import sys
import numpy as np
import torch
from pd_load_probe import (SimulationCfg, Probe, clip, p, th, E, D, ShellMaterial,
                           arena, out, zup, x, n, view, LearnedOptimizer, fb, gpu,
                           AcceptedSample, NativeSearch, forces, pause_if_requested)
from enjade.common.fields import Field

def evaluate(k, gradient_probe=False, smcg_probe=False, motion_probe=False, fit_probe=False, natural_probe=False, update_probe=False, root_probe=False, ab_probe=False):
    cfg=SimulationCfg(dt=1/300,sweeps=1)
    cfg.solver.inner=100;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
    area=arena.Area()
    requested={}
    def record_alloc(frame,event,value):
        if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
            obj=frame.f_locals.get('self')
            if hasattr(obj,'address'):requested[obj.address]=max(requested.get(obj.address,0),obj.nbytes)
    sys.setprofile(record_alloc)
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),
                    stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
    sys.setprofile(None)
    o=probe.owner
    rec=o.contact_recovery.calls
    assert len(rec)==1 and o.pcg.inner==100
    net=LearnedOptimizer().cuda().eval()
    net.load_state_dict(torch.load(out/'weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    if gradient_probe or smcg_probe or motion_probe or fit_probe or natural_probe or update_probe or root_probe or ab_probe:
        from primal_dual import ResidualOperator
        fb.Operator=ResidualOperator
    state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
    line=NativeSearch(o,probe)
    state.search=line
    orig=state.backend.evaluate_native
    def refresh(owner,*,first,refresh=True):
        if refresh:owner.refresh_outer(first)
        orig(owner,first=first,refresh=False)
    state.backend.evaluate_native=refresh
    op=state.local.contacts[o]
    trial=op.x
    body=zup(np.load('../long_fb/full.npz')['body'])
    saved=np.load(out/'fbpd500_settled.npz')['q']
    X=np.concatenate([saved[k-2],body[k-1]]);Y=np.concatenate([saved[k-3],body[k-2]])
    clip.state=X,(X-Y)*300,np.concatenate([x,body[k]])
    probe.prepare(k);state.prepare([0],[0])
    if update_probe:
        from pd_update_size import row_before, row_after, compare
        training_rows=[]
    for outer_i in range(1,15):
        pause_if_requested(torch.cuda.synchronize)
        if update_probe and outer_i>=8:
            tape=row_before(state)
        state.step(False)
        assert state.result[0]
        if update_probe and outer_i>=8:
            training_rows.append(row_after(state,line,tape,op))
    def observe():
        R,vals=forces(o,trial,op.free)
        return R, [float(t) for t in vals]
    R0,base=observe()
    x0=trial.clone()
    anchor0=state.backend.anchors[0].clone()
    # Native buffers for the world, plus tensors owned by the training bridge.
    external=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,op.g,op.z,op.rhs,op.B,op.old,op.keys,op.pb,op.po,op.live,
              state.backend.outputs[o],line.steps,line.err,*state.backend.enabled]
    copies=[v.clone() for v in external]
    slots=view(o.contact.history.rows)[0,:int(view(o.integration.status)[0,1])].clone()
    slots=slots[slots>=0].long()
    lambda0=view(o.contact.history.state)[0,slots,:3].clone()
    keys0=view(o.contact.history.keys)[0,:,slots].clone()
    area.saved=[(v.address,requested[v.address]) for v in arena.scratch.values()]
    print('snapshot GiB',sum(nbytes for _,nbytes in area.saved)/2**30,(16*2**30-area.left)/2**30,flush=True)
    area.park(0)
    def restore():
        area.park(1)
        for v,copy in zip(external,copies):v.copy_(copy)
        o.contact_recovery.calls=()
        o.linesearch=None
        state.search=line
        assert torch.equal(trial,x0) and torch.equal(state.backend.anchors[0],anchor0)
        assert torch.equal(view(o.contact.history.keys)[0,:,slots],keys0)
        assert torch.equal(view(o.contact.history.state)[0,slots,:3],lambda0)
        torch.testing.assert_close(observe()[0],R0,atol=2e-7,rtol=1e-6)
    if update_probe:
        compare(k,state,line,op,restore,training_rows)
        return
    if ab_probe:
        from pd_balance_eval import compare
        compare(k,state,probe,op,line,restore)
        return
    if root_probe:
        from pd_soc_root import check
        check(k,state,o,op,restore)
        return
    if natural_probe:
        from pd_natural_check import check
        check(k,state,o,op,line,restore)
        return
    if fit_probe:
        from pd_finite_motion import fit
        fit(k,state,o,op,line,restore,x0)
        return
    if motion_probe:
        from pd_motion_gradient import compare
        compare(k, state, o, op, line, restore, x0)
        return
    if smcg_probe:
        from pd_smcg_trial import compare
        compare(k,state,o,op,line,restore,x0)
        return
    if gradient_probe:
        from pd_gradient_path import diagnose
        diagnose(k,state,o,op,restore)
        return
    vectors={}; report={'frame':k,'force_columns':['sphere_load_N','active_sphere_rows','vector_rms_N','axial_torque_Nm','net_z_N','weighted_negative_gap_mm'],'initial':base}; disps={}
    for branch in ['nedo','native_pcg','nedo_native','pcg_same_length_soc','pcg_soc','nedo_repeat']:
        pause_if_requested(torch.cuda.synchronize)
        restore()
        if branch in ('native_pcg','nedo_native'):
            o.linesearch=line.line;o.contact_recovery.calls=rec
            o.pcg.history.zero_()
            def status(when):
                print(when,view(o.integration.status).tolist(),view(o.assembly.data.diagnostic).tolist(),flush=True)
            status('before assemble')
            # Re-evaluate native contact tangent at the shared incoming lambda on the
            # existing geometry. Rebuild the numeric row list once (response appends).
            h=o.contact.history
            view(h.numeric_slots)[:,-1].zero_()
            view(h.numeric_counts).zero_()
            o.assemble_outer(0)
            status('assembled')
            print('native_pre_residual_diff',float((observe()[0]-R0).norm()/n**.5),flush=True)
            if branch=='native_pcg':o.solve_outer()
            else:
                step=disps['nedo']
                o._reset_predictor(False)
                state.backend.load_proposal(step[None],torch.ones(1,dtype=torch.bool,device='cuda'))
                o.linesearch=None  # use the exact accepted NeDO displacement
                o.finish_outer()
            status('applied')
            o.prepare_outer(0)
            status('post')
        else:
            if branch.startswith('pcg'):
                step=disps['native_pcg'].clone()
                if branch=='pcg_same_length_soc':step.mul_(disps['nedo'][:n].norm()/step[:n].norm())
                state.search=lambda _:step[None]
            state.step(False)
            if not state.result[0]: print('invalid',branch,view(o.integration.status).tolist(),view(o.assembly.data.diagnostic).tolist(),flush=True)
            assert state.result[0]
        assert not view(o.integration.status)[0,2] and not view(o.assembly.data.diagnostic).any()
        r,v=observe()
        d=trial.double()-x0.double()
        disps[branch]=d.float()
        mass=op.s[0,int(op.i[0,Field.particle_mass]):][:n].double()
        cloth=d[:n]
        xy=x0[:n,:2].double()
        theta=(mass*(xy[:,0]*cloth[:,1]-xy[:,1]*cloth[:,0])).sum()/(mass*xy.square().sum(1)).sum()
        length=cloth.norm(dim=1)*1e6
        report[branch]={'forces':v,'rms_um':float(length.square().mean().sqrt()),'median_um':float(length.median()),
                        'com_um':(1e6*(mass[:,None]*cloth).sum(0)/mass.sum()).tolist(),'peak_um':float(length.max()),
                        'angle_deg':float(theta.rad2deg()),'alpha':float(line.stats[0,0]) if branch in ('nedo','native_pcg','nedo_repeat') else None}
        h=o.contact.history
        rows=view(h.rows)[0,:int(view(o.integration.status)[0,1])].long()
        rows=rows[rows>=0]
        packet=view(o.assembly.contact_inputs)[0,rows]
        ids=packet[:,:4].contiguous().view(torch.int32).long()
        wt=packet[:,4:8].double()
        lam=view(h.state)[0,rows,:3].double()
        highest=torch.where(wt!=0,ids,-1).amax(1)
        valid=(ids>=0)&(ids<n)&(wt!=0)
        vectors[branch+'_lambda']=lam.cpu().numpy()
        vectors[branch+'_normal']=view(h.state)[0,rows,4:7].cpu().numpy()
        vectors[branch+'_keys']=view(h.keys)[0,:,rows].T.cpu().numpy()
        vectors[branch+'_witness']=packet[:,:8].contiguous().view(torch.int32).cpu().numpy()
        for group,select in {'sphere':(highest>=n)&(highest<n+2562),'floor':highest>=n+2562,'cloth':highest<n}.items():
            mask=valid & select[:,None]
            f=torch.zeros_like(r)
            f.index_add_(0,ids[mask],(wt[:,:,None]*lam[:,None])[mask])
            vectors[branch+'_'+group]=f.cpu().numpy()
        vectors[branch+'_bulk']=op.free.r[:n].cpu().numpy().copy()
        vectors[branch+'_dx']=cloth.cpu().numpy();vectors[branch+'_R']=r.cpu().numpy()
        print(branch,report[branch],flush=True)
    a=disps['nedo'][:n].double();b=disps['native_pcg'][:n].double()
    report['cosine']=float((a*b).sum()/(a.norm()*b.norm()))
    report['projection_fraction']=float((a*b).sum()/b.square().sum())
    report['repeat_diff_rms_um']=float((a-disps['nedo_repeat'][:n]).norm()/n**.5*1e6)
    report['same_step_diff_rms_um']=float((b-disps['pcg_soc'][:n]).norm()/n**.5*1e6)
    report['cross_bulk_max_abs_N']=float(np.abs(vectors['native_pcg_bulk']-vectors['pcg_soc_bulk']).max())
    print('checks',report['repeat_diff_rms_um'],report['same_step_diff_rms_um'],flush=True)
    report['nedo_same_step_diff_rms_um']=float((a-disps['nedo_native'][:n]).norm()/n**.5*1e6)
    np.savez_compressed(out/f'matched_{k}_vectors.npz',trial=x0[:n].cpu().numpy(),initial_R=R0.cpu().numpy(),mass=mass.cpu().numpy(),**vectors)
    (out/f'matched_{k}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.no_grad(),torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
        evaluate(int(sys.argv[1]), sys.argv[2:]==['--gradient'], sys.argv[2:]==['--smcg'], sys.argv[2:]==['--motion-gradient'], sys.argv[2:]==['--finite-motion'], sys.argv[2:]==['--natural'], sys.argv[2:]==['--update-size'], sys.argv[2:]==['--soc-root'], sys.argv[2:]==['--balance-ab'])
