from fixed60 import *
import time,sys
@torch.no_grad()
def measure(specs):
    arms.configure('log')
    net=GraphPolicy('mamba-row-soc').cuda().eval()
    area=fb.Area()
    clip.state=state(605)
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True)
        s=AcceptedSample('rotation',p,{'frame':605},probe)
        w=fb.WorldBatch([s],net,1)
    assert probe.owner.linesearch is None
    w.predictors[probe.owner].initialize=lambda cold:None
    op=w.local.contacts[probe.owner]
    for spec in specs:
        name,st=spec.split('/')
        t=int(st)
        dest=root/'full'/name
        path=dest/f'weights_{t:06d}.pt'
        output=dest/f'sphere_{t:06d}.json'
        if output.exists():continue
        for i in range(360):
            if path.exists():break
            time.sleep(1)
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(ck['network'])
        rows=[]
        for ix,k in enumerate(range(605,1201,10)):
            clip.state=state(k)
            probe.prepare(k)
            w.prepare([0],[0])
            assert np.array_equal(ini[ix],w.backend.trials[0][:n].cpu().numpy())
            vals=[];coeff=[]
            for j in range(1,16):
                if not w.run([0],train=False)[0][0]:break
                coeff.append([w.last_alpha[0],0.])
                r=op.rhs[:n].double()
                vals.append(torch.stack([r.norm()/np.sqrt(n),r.sum(0).norm(),w.history.dx.norm(dim=-1).max()*1000]))
            rows.append(dict(frame=k,coefficients=coeff,series=torch.stack(vals).tolist() if vals else []))
        output.write_text(json.dumps(rows,allow_nan=False))
        for j in [1,5,15]:
            z=[x['series'][j-1][0]for x in rows if len(x['series'])>=j]
            print(spec,j,len(z),np.median(z) if z else None,flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):measure(sys.argv[1:])
