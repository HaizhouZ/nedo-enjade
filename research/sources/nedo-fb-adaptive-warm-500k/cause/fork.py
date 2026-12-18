from probe import *
from nedo.nn.network import node_features
def fork(sm,s,w,name,rate,f,k,other,rep):
    w.net.load_state_dict(ck(name))
    s.check['frame']=3;s.can_continue=False
    s.probe.clip.velocity_rate=rate
    s.probe.prepare(3);w.prepare([0],[0])
    if f==4:
        assert len(series(w))==15 and w.commit([0])[0]
        s.can_continue=True;advance_recorded_frame(s,4);s.check['frame']=4;w.prepare([0],[])
    assert len(series(w,k-1))==k-1
    o=w.owners[0];op=w.local.contacts[o]
    a=sm.area
    h=w.hist
    saved=[h.last_gradient,h.last_update,h.log_scale,op.rhs,op.B,op.pb,w.backend.outputs[o],op.live,op.keys,op.old,op.po]
    saved.extend(torch.from_dlpack(t) for t in (o.assembly.data.metadata,o.assembly.data.coefficients))
    data=[t.clone() for t in saved]
    info=trial_info(w)
    a.park(0)
    hist=h.clone()
    kw=dict(gradient=-w.force(),history=hist,pinned=w.mask,graph=w.graph)
    d,hh=w.net(**kw);d2,hh2=other(**kw)
    origfeat,_=node_features(**{t:u for t,u in kw.items() if t!='graph'})
    results=[]
    for arm in ['base','swap_scale','swap_dir','scale_hold','one_d_0.25','one_s_0.25','pair_0.25','pair_0.0625','zero_sec','reset','base_end']:
        a.park(1)
        for dst,src in zip(saved,data):dst.copy_(src)
        assert trial_info(w)==info
        if arm.startswith('pair_'):
            ratio=float(arm.split('_')[-1])
            h.last_update.mul_(ratio);h.log_scale.add_(math.log(ratio))
        if arm in ('zero_sec','reset'):
            h.last_gradient.zero_();h.last_update.zero_()
            if arm=='reset':h.log_scale.fill_(math.log(w.net.initial_scale))
        feat,_=node_features(gradient=-w.force(),history=h,pinned=w.mask)
        def choose(module,args,kwargs,out):
            dx,hn=out
            ls=hn.log_scale
            if arm=='swap_scale':ls=hh2.log_scale;dx=dx*torch.exp(ls-hn.log_scale)
            elif arm=='swap_dir':dx=d2*torch.exp(ls-hh2.log_scale)
            elif arm=='scale_hold':ls=hist.log_scale;dx=dx*torch.exp(ls-hn.log_scale)
            elif arm=='one_d_0.25':dx=dx*.25
            elif arm=='one_s_0.25':ls=ls-math.log(4)
            return dx,History(hn.last_gradient,dx,ls)
        hook=w.net.register_forward_hook(choose,with_kwargs=True)
        rows=series(w,1);hook.remove()
        if rows:rows.extend(series(w,15-k))
        ok=len(rows)==16-k and w.commit([0])[0]
        res=dict(name=name,rate=rate,f=f,k=k,rep=rep,arm=arm,info=info,feat_diff=float((feat-origfeat).abs().max()),rows=rows,success=bool(ok))
        results.append(res)
    print(name,rate,f,k,rep,' '.join('%s=%.4g%s'%(r['arm'],r['rows'][-1]['force'] if r['rows'] else -1,'' if r['success'] else '!') for r in results),flush=True)
    return results
@torch.no_grad()
def main2():
    sm,s,w=start()
    ref=network();ref.load_state_dict(ck('run_200000'))
    v=s.probe.clip.velocity_rate
    result=[]
    for rep in range(3):
        for name,rate,f,k in [('run_250000',v,3,8),('run_250000',v,3,7),('inward_154200',v,4,1),('inward_154200',1.,4,1),('inward_152400',v,4,1),('base_154200',v,4,1)]:
            result.extend(fork(sm,s,w,name,rate,f,k,ref,rep))
            save('fork',result)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main2()
