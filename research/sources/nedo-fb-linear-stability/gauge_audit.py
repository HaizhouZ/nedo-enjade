import math,csv,sys,os
from sphere60 import *
from training.nedo_fb.protocol import CONFIG
def audit(tag):
    src = np.load("../contact3/rollout/PCG5x8_settled.npz")["q"]
    area = fb.Area()
    net = load_model(tag).train()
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
    buf={}
    def hook(key):
        def capture(_,args,val):
            x=val[0] if key=='d' else val
            buf[key]=x.detach()
            def save_grad(g):buf[key+'g']=g.detach()
            x.register_hook(save_grad)
        return capture
    for module,key in [(net,'d'),(net.direction_head[-1],'u'),(net.scale_head[-1],'z')]:
        module.register_forward_hook(hook(key))
    def step():
        w.step(True)
        u,z=buf['u'].double(),buf['z'].double()
        gu=buf['dg'].double()*net.next_scale.exp().double()
        gz=(buf['dg'].double()*buf['d'].double()).sum(1,True)
        tiny=1e-40
        nu,nz=gu.norm(),gz.norm()
        tot=(nu.square()+nz.square()).sqrt().clamp_min(tiny)
        def measure(x,y):
            ux=(u*x).sum(1,True)
            diff=y-ux
            cancel=diff.norm()/(y.norm()+ux.norm()).clamp_min(tiny)
            energy=(diff.square()/(1.+u.square().sum(1,True))).sum()
            share=energy/(x.square().sum()+y.square().sum()).clamp_min(tiny)
            return [cancel,share.clamp_min(0.).sqrt()]
        split=gu/nu.clamp_min(tiny),gz/nz.clamp_min(tiny)
        pair=gu/tot,gz/tot
        x,y=buf['ug'].double(),buf['zg'].double()
        if CONFIG.arm in ['penalty','joint','half','both']:
            x=x-torch.where(nu>0,u/(.2*math.sqrt(w.n*3)),0.)
            y=y-torch.where((nu if CONFIG.arm in ('joint','both') else nz)>0,z/1.25,0.)
        expect=pair if CONFIG.arm in ('joint','both') else split
        err=torch.maximum((x-expect[0]).abs().max(),(y-expect[1]).abs().max())
        return torch.stack([w.result[0],w.result[1],nu,nz,*measure(*split),*measure(*pair),*measure(x,y),err])
    names='valid finite nu nz split_rel split_projection joint_rel joint_projection actual_rel actual_projection error'.split()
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
            r=dict(frame=k,t=t,**dict(zip(names,vals)))
            rows.append(r)
            if not r['valid']:break
            assert r['finite'] and np.isfinite(vals).all()
    dest=Path(tag).parent.parent/'gauge'
    dest.mkdir(exist_ok=True)
    with (dest/(Path(tag).stem+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    v=[r for r in rows if r['valid'] and r['nu'] and r['nz']]
    print(CONFIG.arm,len(v),{k:np.percentile([x[k] for x in v],[50,90,100]).round(8).tolist() for k in names[4:]})
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):audit(sys.argv[1])
