"""Read-only audit using the original validator and restored trial state."""
import trial_gradient as t, json
from fb import torch,gpu
from training.enjade_matrix import apply_cloth_matrix_views
def dot(u,v):return (u.double().flatten()@v.double().flatten()).item()
def norm(u):return u.double().norm().item()
def audit(w,s,f,area,req,out):
    w.prepare([0],[0])
    for _ in range(15):assert t.step(w)[0]['ok']
    assert w.commit([0])[0]
    s.can_continue=True
    t.advance_recorded_frame(s,s.check['frame']+1)
    assert s.recorded_upload.status.item()==0
    w.prepare([0],[])
    o=w.owners[0];op=w.local.contacts[o];n=w.n;net=w.net
    params={k:torch.load('run/weights_%06d.pt'%k,map_location='cuda',weights_only=True)['network'] for k in (40000,50000)}
    print('n',n,'shapes', [x.shape for x in op.inputs],[x.shape for x in op.plane],flush=True)
    for j in range(1,16):
        restore=t.snapshot(w,area,req)
        x=op.x.clone();b=w.force()[0].clone()
        op.free.force_only();bulk=op.free.r[:n].clone()
        initcontact=b+bulk
        status,rows,keys,state,data,C,P=op.inputs
        slots=rows.flatten()[:int(status.flatten()[1])].long()
        slots=slots[(slots>=0)&(slots<op.cap)]
        slots=slots[C.flatten()[slots]>0]
        packets=P.reshape(-1,20)[slots].clone()
        ids=packets[:,:4].contiguous().view(torch.int32).long()
        ww=packets[:,4:8].double()*((ids>=0)&(ids<n))
        ids=ids.clamp(0,n-1)
        K=op.B[slots,3:].reshape(-1,3,3).transpose(1,2).double()
        kp=op.pb[:,3:].reshape(op.p,op.N,3,3).transpose(-1,-2)[:,:n].double()
        pmask=(op.plane[1].reshape(op.p,op.N)[:,:n]!=0)&(op.plane[3].reshape(op.p,op.N)[:,:n]>0)
        kp=torch.where(pmask[:,:,None,None],kp,0.)
        def scatter(F):
            ans=torch.zeros((n,3),dtype=torch.double,device=x.device)
            return ans.index_add_(0,ids.flatten(),(ww[...,None]*F[:,None,:]).reshape(-1,3))
        def socK(d):
            u=(ww[...,None]*d[ids].double()).sum(1)
            return scatter((K@u.unsqueeze(-1)).squeeze(-1))+(kp.sum(0)@d.double().unsqueeze(-1)).squeeze(-1)
        calcF=scatter(op.B[slots,:3].double())+torch.where(pmask[:,:,None],op.pb[:,:3].reshape(op.p,op.N,3)[:,:n],0).sum(0)
        print('outer',j,'counts',len(slots),int(pmask.sum()),'rhs recon',norm(calcF-initcontact),'vs',norm(initcontact),'b',norm(b),flush=True)
        def trial(which,d=None):
            restore()
            net.load_state_dict(params[which])
            if d is not None:
                h=net.register_forward_hook(lambda m,args,y:(d[None],y[1]))
            row,g=t.step(w)
            if d is not None:h.remove()
            assert row['ok']
            return dict(**row,d=w.history.dx[0].clone(),g=g[0].clone(),lin=w.local.frozen[o][1][:n].clone(),r=-op.rhs[:n].clone(),bulk=op.free.r[:n].clone(),actual=(op.x-x)[:n].clone())
        u,v=trial(40000),trial(50000)
        diff=v['d']-u['d']
        def setup(remove):
            restore()
            if remove:
                P.reshape(-1,20)[:,11:17].zero_()
                op.plane[1].zero_()
            w.local.linearize(w)
            assert not int(w.local.diag[o].count_nonzero())
            def mv(d):
                full=torch.zeros_like(op.x);full[:n]=d
                return apply_cloth_matrix_views(w.local.views[o],full)[:n].clone()
            return [mv(row['d']) for row in (u,v)]
        def recovery(d,alpha):
            restore()
            full=torch.zeros_like(op.x)
            full[:n]=alpha*d
            op.apply(op.g,full,1)
            mesh=op.old[slots,17:20].double()
            planes=op.po[:,:3].reshape(op.p,op.N,3)[:,:n]
            return scatter(mesh)+torch.where(pmask[:,:,None],planes,0.).sum(0).double()
        if f=='layered4' and j in (1,4,5,6):
            for row in (u,v):
                d=row['d']
                row['fd_K']={str(h):dot(d,recovery(d,-h)-recovery(d,h))/(2*h) for h in (.01,.001,.0001)}
        A=setup(False)
        H=setup(True)
        summary=dict(family=f,outer=j,n=n,mesh=len(slots),plane=int(pmask.sum()),b=norm(b),contact_reconstruction_N=norm(calcF-initcontact),sym_rel=abs(dot(u['d'],A[1])-dot(v['d'],A[0]))/max(abs(dot(u['d'],A[1])),1e-20))
        for k,row,ad,hd in zip(('40','50'),(u,v),A,H):
            d=row['d'];kd=socK(d)
            dr=row['r']+b
            truebulk=row['bulk']-bulk
            dc=dr-truebulk
            lin=row['lin']
            a=dict(fd_K=row.get('fd_K'),q=row['q'],soc=row['soc'],force=row['force'],btd=dot(b,d),dAd=dot(d,ad),dHd=dot(d,hd),dKnative=dot(d,ad-hd),dKsoc=dot(d,kd),dKactual=dot(d,dc),dHactual=dot(d,truebulk),
                 bulk_defect=norm(truebulk-hd),contact_defect=norm(dc-(ad-hd)),soc_contact_defect=norm(dc-kd),native_contact=norm(ad-hd),soc_contact=norm(kd),actual_contact=norm(dc),
                 disp_rel=norm(row['actual']-d)/norm(d),grad_check=norm(lin-(ad-b))/norm(b),q_check=dot(d,ad*.5-b)-(row['q']-row['soc']),lin_rms=norm(lin)/n**.5,
                 grad_proj=dot(row['g'],diff),quad_proj=dot(lin,diff),post_proj=dot(row['r'],diff),
                 aligned_q=row['q']+.5*dot(d,kd-(ad-hd)))
            summary[k]=a
            print(k,'K native / SOC / measured',*[round(a[z],7) for z in ['dKnative','dKsoc','dKactual']],'model check',a['q_check'],a['grad_check'],'RMS',a['lin_rms'],a['force'],flush=True)
        if f=='layered4' and j in (1,4,5,6):
            for k,row in [('40',u),('50',v)]:
                for h in (.1,.02,.005):
                    plus,minus=[trial(50000,row['d']+e*diff) for e in (h,-h)]
                    summary[k]['fd_'+str(h)]={z:(plus[z]-minus[z])/(2*h) for z in ('q','soc','force')}
        print(json.dumps(summary),file=out,flush=True)
        restore();del restore
        net.load_state_dict(params[50000])
        assert t.step(w)[0]['ok']
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        t.run(50000,experiment=audit,prefix='audit_objective')
