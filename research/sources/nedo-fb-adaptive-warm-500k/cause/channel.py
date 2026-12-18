from probe import *
def controlled(net,kw,res,mode):
    h=kw['history'];g=kw['gradient']
    # Only change relative magnitude, keep all coordinates and signs.
    prev=h.last_gradient.norm()
    ratio=g.norm()/prev.clamp_min(1.e-20)
    ratio=ratio.clamp_min(1.)
    v=History(h.last_gradient*ratio,h.last_update,h.log_scale)
    d,hn=res
    alt,ha=net.forward(**dict(kw,history=v))
    if mode=='scale':
        u=d*torch.exp(ha.log_scale-hn.log_scale)
        return u,History(hn.last_gradient,u,ha.log_scale)
    if mode=='direction':
        u=alt*torch.exp(hn.log_scale-ha.log_scale)
        return u,History(hn.last_gradient,u,hn.log_scale)
    return res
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
    for arm in ('base','scale_once','direction_once','scale_follow','direction_follow','base_end'):
        a.park(1)
        for dst,src in zip(saved,data):dst.copy_(src)
        assert trial_info(w)==info
        feat,_=node_features(gradient=-w.force(),history=h,pinned=w.mask)
        def choose(module,args,kwargs,out):
            return controlled(module,kwargs,out,arm.split('_')[0])
        hook=w.net.register_forward_hook(choose,with_kwargs=True)
        rows=series(w,1)
        if arm.endswith('_once'):hook.remove()
        if rows:rows.extend(series(w,15-k))
        hook.remove()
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
        for name,rate,f,k in [('run_250000',v,3,8),('run_250000',v,3,6),('inward_154200',v,4,1),('inward_154200',1.,4,1),('inward_152400',v,4,1),('base_154200',v,4,1)]:
            result.extend(fork(sm,s,w,name,rate,f,k,ref,rep))
            save('channel',result)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main2()
