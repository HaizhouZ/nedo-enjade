import fb
from fb import torch, np, gpu, Path, json, WorldBatch, pause_if_requested
from sphere import clip,p,th,E,D
from enjade import ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from nedo.nn.network import LearnedOptimizer
import sys, os
FULL=True
STEP=int(os.environ.get("EVAL_STEP",400000))
OUT=Path(os.getenv("EVAL_OUT", f"eval{STEP:06d}"))
ROOTS={"frozen":Path("../official_fb/train"),"tail":Path("train")}
def weights(key):
    return ROOTS[key]/f"weights_{STEP:06d}.pt"

# Validation only. Inspect the bound geometry at every native force call,
# including CUDA graph replays. Never recompute or score the anchor RHS.
class WorldBatch(fb.WorldBatch):
    def __init__(self,*args):
        super().__init__(*args)
        self.bound=[]
        for i,o in enumerate(self.owners):
            pos=torch.from_dlpack(o.integration.positions).view(-1,3)
            trial=self.backend.trials[i]
            anchor=self.backend.anchors[i]
            stats=torch.zeros(3,device=pos.device)
            self.bound.append(stats)
            def checked(pos=pos,trial=trial,anchor=anchor,stats=stats,fn=self.backend.force[o]):
                stats[0].add_(1)
                stats[1].copy_(torch.maximum(stats[1],(pos-trial).abs().amax()))
                stats[2].add_(((trial-anchor).abs().amax()>1e-6).float())
                fn()
            self.backend.force[o]=checked
    def verify_trial(self,label):
        checks=torch.stack(self.bound).tolist()
        print('TRIAL_BIND',label,checks,flush=True)
        assert all(count==201 and err==0 for count,err,separated in checks),checks
        for x in self.bound:x.zero_()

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
    for key in sys.argv[1:] or ['frozen','tail']:
        w=torch.load(weights(key),map_location='cpu',weights_only=True)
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
        state.verify_trial(('sphere',key))
        print(key,len(curve)-1,[curve[k] for k in (0,15,30,50,100,200) if k<len(curve)],float(np.median(curve[151:])) if len(curve)==201 else None,flush=True)
        (out/(key+'.json')).write_text(json.dumps(dict(curve=curve,scale=scale),allow_nan=False))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):evaluate()
