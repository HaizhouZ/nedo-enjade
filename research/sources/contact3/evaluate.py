import fb
from fb import torch, np, gpu, Path, json, WorldBatch, pause_if_requested
from sphere import clip,p,th,E,D
from enjade import ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from nedo.nn.network import LearnedOptimizer
import sys, os
FULL=os.environ.get("FULL_FB")=="1"
OUT=Path("eval500" if FULL else "eval")
ROOTS={"baseline":Path("../schur_unit/train500"),"contact":Path("train500")} if FULL else {k:Path(k) for k in ("baseline","contact")}
def weights(key):
    return ROOTS[key]/("weights_500000.pt" if FULL else "weights_006000.pt")

@torch.no_grad()
def evaluate():
    a=np.load('../fb_sphere/frame.npz')
    clip.state=a['q'],a['v'],a['y']
    probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=False)
    s=AcceptedSample('sphere',p,probe(720,check_contacts=False),probe)
    assert not s.check['status']
    net=LearnedOptimizer().cuda().eval()
    state=WorldBatch([s],net,1)
    out=OUT;out.mkdir(exist_ok=True)
    for key in sys.argv[1:] or ['baseline','contact']:
        w=torch.load(weights(key),map_location='cpu',weights_only=True)
        state.precondition=key=='contact'
        state.capture=None;state.warm=0
        net.load_state_dict(w['network'])
        probe.prepare(720)
        state.prepare([0],[0])
        curve=[];scale=[]
        for j in range(200):
            pause_if_requested(torch.cuda.synchronize)
            ok,finite,post,pre=state.run([0],train=False)
            if j==0:
                curve.append(pre[0])
                assert abs(pre[0]-.009309077635407448)<1e-6,pre
            else:assert abs(pre[0]-curve[-1])<1e-6
            if not ok[0] or not np.isfinite(post[0]):break
            curve.append(post[0]);scale.append(state.hist.log_scale.exp().view(-1).tolist())
        print(key,len(curve)-1,[curve[k] for k in (0,15,30,50,100,200) if k<len(curve)],float(np.median(curve[151:])) if len(curve)==201 else None,flush=True)
        (out/(key+'.json')).write_text(json.dumps(dict(curve=curve,scale=scale),allow_nan=False))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):evaluate()
