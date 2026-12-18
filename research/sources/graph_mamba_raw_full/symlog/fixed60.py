import sys,os,json
from pathlib import Path
import arms,fb,torch,numpy as np
from enjade import ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from graph_policy import GraphPolicy
root=Path(__file__).resolve().parent
ref=root.parents[1]/'nedo-fb-natural-schur-soc-500k/run/rotation'
src=np.load(root.parents[1]/'contact3/rollout/PCG5x8_settled.npz')['q']
ini=np.load(ref/'sweep400_500/dist/500000.npz')['initial']
os.chdir(root.parent/'run/rotation')
sys.path.insert(0,os.getcwd())
from sphere import clip,p,th,E,D,n,zup,x
body=zup(np.load('full.npz')['body'])
def state(k):
    a=np.concatenate([src[k-2],body[k-1]])
    b=np.concatenate([src[k-3],body[k-2]])
    return a,(a-b)*300,np.concatenate([x,body[k]])
@torch.no_grad()
def run(arm,seed,step):
    arms.configure(arm)
    dest=root/f'{seed}_{arm}'
    ck=torch.load(dest/f'weights_{step:06d}.pt',map_location='cpu',weights_only=True)
    assert ck['arm']==arm
    net=GraphPolicy(ck['graph_model']).cuda().eval()
    net.load_state_dict(ck['network'])
    area=fb.Area()
    clip.state=state(605)
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True)
        s=AcceptedSample('rotation',p,{'frame':605},probe)
        w=fb.WorldBatch([s],net,1)
    assert probe.owner.linesearch is None
    # The archived states use native gravity prediction, not adaptive cold start.
    w.predictors[probe.owner].initialize=lambda cold:None
    rows=[]
    for ix,k in enumerate(range(605,1201,10)):
        clip.state=state(k)
        probe.prepare(k)
        w.prepare([0],[0])
        err=float(np.abs(ini[ix]-w.backend.trials[0][:n].cpu().numpy()).max())
        assert err<1e-6,(k,err)
        for j in range(1,16):
            good=w.run([0],train=False)[0][0]
            op=w.local.contacts[w.owners[0]]
            r=op.rhs[:n].double()
            record=dict(frame=k,outer=j,valid=bool(good),initial_error=err)
            if good:
                record.update(force=r.norm().item()/np.sqrt(n),net_N=r.sum(0).norm().item(),dx_mm=1000*w.history.dx.norm(dim=-1).max().item())
            rows.append(record)
            if not good:break
    output='fixed60.json' if step==6000 else f'fixed60_{step:06d}.json'
    (dest/output).write_text(json.dumps(rows,allow_nan=False))
    print(arm,'error',max(y['initial_error'] for y in rows))
    for j in (1,5,15):
        a=[r['force'] for r in rows if r['outer']==j and r['valid']]
        print(j,len(a),np.percentile(a,[50,90]) if a else 'failed')
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 6000)
