"""Evaluate the true training VJP on matched continuous sphere state. No optimizer."""
from cross_replay import *
fields='ok finite pre_snet schur_z net_z force d_z u_z sz mass_dz q_J soc_J physical_z q_z soc_z unreg_bias reg_bias total_bias measured_bias phys_scale_z reg_scale_z total_scale_z u_grad_norm g_norm check dz_phys dz_reg dz_total dz_raw gd_check d_check'.split()
def branch(w,m,reg):
    o=w.owners[0];op=w.local.contacts[o]
    w.net=m
    data={}
    def tap(key):
        def h(mod,args,ret):
            t=ret[0] if key=='d' else ret
            data[key]=t.detach()
            def grad(x):data[key+'g']=x.detach()
            t.register_hook(grad)
        return h
    hooks=[module.register_forward_hook(tap(k)) for k,module in [('d',m),('u',m.direction_head[-1]),('s',m.scale_head[-1])]]
    def measure():
        b=w.rhs[0][:w.n].sum(0)
        pre=-w.rhs[0][None,:w.n]
        hist=w.hist.clone()
        with torch.enable_grad():w.step(True)
        gu=data['dg']*m.next_scale.exp()
        gz=(data['dg']*data['d']).sum(1,True)
        u=data['u'];s=data['s'];d=data['d']
        ng=gu.norm().clamp_min(1e-30)
        un=gu/ng
        cot=gz/gz.norm().clamp_min(1.e-30)
        if reg:
            penalty=u/(.2*math.sqrt(w.n*3))
            factor=s/1.25
        else:
            penalty=torch.zeros_like(u);factor=torch.zeros_like(s)
            un=un*(1.-u.tanh().square())
            cot=cot*(1.-(s/2).tanh().square())*(m.next_scale>-20).float()
        def z(x):return x[...,2].sum()
        q,linear,ok=w.local.frozen[o]
        error=(data['dg']-(linear+op.g[:w.n])).abs().max()
        err=torch.stack([error,(data['ug']-un-penalty).abs().max(),(data['sg']-cot-factor).abs().max()]).max()
        main_ug,main_sg=data["ug"].clone(),data["sg"].clone()
        # Differentiate the actual forward map without custom backward identities.
        from training.nedo_fb.model import features
        with torch.enable_grad():
            past=m.unpack(hist)
            x,_=features(pre,past,w.mask)
            xx=m.input_encoder(x.flatten(0,1))
            for layer in m.blocks:xx=layer(xx,w.graph)
            hid=m.output_norm(xx)[None]
            uu=m.direction_head(hid)
            zz=m.scale_head(hid.mean(1,True))
            origin=math.log(m.initial_scale)
            dd=uu*torch.exp(origin+.5*(past.log_scale-origin)+zz)
            vz=(dd[0,:,2]*op.free.mass[:w.n,0]).sum()/op.free.mass[:w.n,0].sum()
            params=list(m.parameters())
            def vjp(t,v=None):return torch.cat([x.flatten() for x in torch.autograd.grad(t,params,v,retain_graph=True)])
            jac=vjp(vz)
            phys=vjp((uu,zz),(un,cot))
            reg_only=vjp((uu,zz),(penalty,factor))
            original=vjp(dd,data['dg'])
            actual=torch.cat([p.grad.flatten() for p in params])
        dz=lambda a:-torch.dot(jac,a)
        rel=(actual-phys-reg_only).norm()/actual.norm().clamp_min(1.e-20)
        return torch.stack([w.result[0],w.result[1],b.norm(),z(w.rhs[0][:w.n]),z(op.rhs[:w.n]),op.rhs[:w.n].norm()/math.sqrt(w.n),
            z(d)/w.n,z(d/m.next_scale.exp())/w.n,m.next_scale[0,0,2].exp(),(d[0,:,2]*op.free.mass[:w.n,0]).sum()/op.free.dt[0].square(),q,op.metric.sum(),
            z(data['dg']),z(linear),z(op.g[:w.n]),z(un),z(penalty),z(main_ug),m.direction_head[-1].bias.grad[2],z(cot),z(factor),z(main_sg),ng,data['dg'].norm(),err,dz(phys),dz(reg_only),dz(actual),dz(original),rel,(d-dd).abs().max()])
    for i in range(2):measure()
    g=torch.cuda.CUDAGraph()
    with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):rec=measure()
    for f in hooks:f.remove()
    return g,rec
@torch.no_grad()
def main3():
    h,r=load('half').train(),load('raw').train()
    area,clip,probe,sample,w=init(h,'half')
    o=w.owners[0];op=w.local.contacts[o]
    probe.prepare(601);w.prepare([0],[0])
    w.step(False);op.apply(op.g,op.eq_seed,3)
    w.warm=2
    base=capture(w,h)
    graphs={}
    for a,m in [('half',h)]:
        probe.prepare(601);w.prepare([0],[0])
        w.params=list(m.parameters())
        for p in w.params:p.grad=torch.zeros_like(p)
        graphs[a]=branch(w,m,a=='half')
    snap=Snapshot(area,w)
    start=time.monotonic()
    with open(out/'checked_params.csv','w') as f:
        wr=csv.writer(f);wr.writerow(['frame','model','outer',*fields])
        for k in range(601,1201):
            if k==601:probe.prepare(k)
            else:
                advance_recorded_frame(sample,k);sample.check['frame']=k
            w.prepare([0],[0] if k==601 else [])
            if k%10==5:
                snap.transfer(False)
                h0=w.hist.clone();r0=op.rhs.clone();b0=w.rhs[0].clone();x0=op.x.clone()
                for a,graph in graphs.items():
                    snap.transfer(True)
                    assert all(torch.equal(v,z) for v,z in [(w.hist,h0),(op.rhs,r0),(w.rhs[0],b0),(op.x,x0)])
                    rows=run(graph,15)
                    for i,row in enumerate(rows):wr.writerow([k,a,i+1,*row])
                    assert len(rows)==15 and min(min(row[:2]) for row in rows)==1,(k,a,rows[-1])
                snap.transfer(True)
                f.flush()
            rr=run(base,15)
            assert rr[-1][0]
            if k%10==5:
                wr.writerow([k,'repeat',15,1.,1.,*(['']*2),rr[-1][15],rr[-1][6],*(['']*(len(fields)-6))])
            sample.can_continue=w.commit([0])[0]
            assert sample.can_continue
            if k%100==0 or k==605:print('backward',k,time.monotonic()-start,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):main3()
