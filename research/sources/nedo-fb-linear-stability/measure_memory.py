import math,csv,sys,os
from sphere60 import *
from training.nedo_fb.protocol import CONFIG
@torch.no_grad()
def audit(tag):
    src = np.load("../contact3/rollout/PCG5x8_settled.npz")["q"]
    area = fb.Area()
    net = load_model(tag).eval()
    clip = ResetSphere(ref, 600)
    clip.traj = src
    D = 0.003 * 1.1 / 50
    mat = ShellMaterial(
        thickness=0.001, young=52000.0, density=400.0, bending_modulus=D
    )
    p = Physics(
        300.0,
        0.001,
        0.0005,
        0.0001,
        0.0005,
        52000.0,
        400.0,
        D * 12 * (1 - 0.3**2) / (52000.0 * 1e-9),
        0.6,
        100.0,
    )
    with area:
        probe = Probe(
            clip,
            300,
            p.margin,
            gap=p.gap,
            fb_width=p.fb_width,
            material=mat,
            stiffness=p.stiffness,
            friction=p.friction,
            check_assembly=False,
            hybrid_dat="auto",
            cold_reseed=True,
            quadratic=True,
        )
        clip.materials = {i: dict(young=52000.0, thickness=0.001) for i in range(5)}
        sample = AcceptedSample("rotation", p, {"frame": 605}, probe)
        w = fb.WorldBatch([sample], net, 1)
    assert probe.owner.linesearch is None
    from torch.nn import functional as F
    buf={}
    def pre(_,args,kw):buf['in']=kw.copy()
    def output(name):
        def hook(_,args,val):buf[name]=val
        return hook
    net.register_forward_pre_hook(pre,with_kwargs=True)
    net.register_forward_hook(output('d'))
    net.direction_head[-1].register_forward_hook(output('u'))
    net.scale_head[-1].register_forward_hook(output('z'))
    if CONFIG.arm=='edit':net.write_rate.register_forward_hook(output('rate'))
    mem=net.memory
    if mem is not None:mem.proj.register_forward_hook(output('projection'))
    def step():
        w.step(False)
        kw=buf['in'].copy()
        g=kw['gradient']
        peak=g.abs().flatten().argmax().view(1)
        raw=buf['u'].flatten().index_select(0,peak)
        u_slope=1.-raw.tanh().square()
        if CONFIG.arm=='edit':
            tau=F.softplus(buf['rate'])
            z_slope=tau/(1.+tau)*(net.next_scale>-20)
        else:z_slope=(1-(buf['z']*.5).tanh().square())*(net.next_scale>-20)
        y=buf['d']
        scale=net.next_scale
        if mem is not None:
            q,k,v,beta,write,r,gate=buf['projection'].split([8,8,32,8,32,8,32],-1)
            k=F.normalize(F.silu(k),dim=-1,eps=1e-6)
            retention=torch.exp(-mem.log_rate.exp()*F.softplus(r+mem.dt_bias))
            K=torch.eye(8,device=k.device)-(k.transpose(1,2)@(beta.sigmoid()*k))
            mat=(K*retention)[0]
            memory_norm=net.next_memory.norm()
            gate_min=torch.cat([beta.sigmoid(),write.sigmoid()],-1)
            gate_low=((gate_min<.01)|(gate_min>.99)).float().mean()
        else:
            mat=g.new_zeros(8,8)
            gate_low=memory_norm=g.new_zeros(())
        h=kw['history'].clone()
        h[...,:3].mul_(2.)
        kw.update(gradient=g*2.,history=h)
        y2=net(**kw)
        gain=(net.next_scale-scale).abs().max()
        obs=torch.stack([w.result[0],u_slope[0],z_slope.min(),gain,(y2-y).norm()/y.norm().clamp_min(1e-30),memory_norm,gate_low])
        return torch.cat([obs,mat.flatten()])
    starts=np.load(source)['initial']
    def reset(k):
        probe.prepare(k)
        w.prepare([0],[0])
    reset(605)
    step();step()
    graph=torch.cuda.CUDAGraph()
    with fb.gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        result=step()
    rows=[]
    for i,k in enumerate(range(605,1201,10)):
        reset(k)
        assert abs(starts[i]-w.backend.trials[0][:w.n].cpu().numpy()).max()<1e-6
        for t in range(1,16):
            graph.replay()
            vals=result.tolist()
            if not vals[0]:break
            A=np.asarray(vals[7:]).reshape(8,8)
            rows.append(dict(frame=k,t=t,sigma=np.linalg.norm(A,2),**dict(zip('direction_slope ctrl_min_slope log_s_change relative_d_change memory_norm gates_at_ends'.split(),vals[1:7]))))
    dest=Path(tag).parent.parent/'memory'
    dest.mkdir(exist_ok=True)
    with (dest/(Path(tag).stem+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    if rows:
        summary={name:np.percentile([r[name] for r in rows],[50,90,100]).round(6).tolist() for name in rows[0] if name not in ('t','frame')}
        print(tag,len(rows),summary,'sigma>1',sum(r['sigma']>1.000001 for r in rows),'dir <.02',sum(r['direction_slope']<.02 for r in rows),'ctrl <1e-4',sum(r['ctrl_min_slope']<1.e-4 for r in rows),flush=True)
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):audit(sys.argv[1])
