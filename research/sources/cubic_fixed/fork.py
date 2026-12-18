from pathlib import Path
import os,sys,copy,json,hashlib
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'official_pcg'),str(here.parent/'official_repro')]
os.chdir(os.environ['O'])
from scene_test import *
from nedo.state import History
from yielding import pause_if_requested
paths={'05':Path('checkpoints/2026-12-05.pt'),'08':Path('checkpoints/2026-12-08.pt'),'R':here.parent/'official_repro/run/weights_500000.pt'}
assert not w.has_pins and abs(c.physics.dt-1/300)<1e-10
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=dict(frames=frames,model_sha={k:sha(v) for k,v in paths.items()},state_sha={k:sha(root/f'{k}.pt') for k in frames},config=str(c),metric='RMS of gradient across all free xyz at accepted candidate, no separate anchor',prefix=30,end=200,late=[151,200],origin='official-05 frame trajectory with saved history')
mp=here/'manifest.json'
if mp.exists():assert json.load(open(mp))==json.loads(json.dumps(manifest))
else:mp.write_text(json.dumps(manifest,indent=2))
nets={};refs=[]
for tag,path in paths.items():
 ck=inference_weights(load_checkpoint(path))
 n=LearnedOptimizer(**ck['config']['network']).to(device).eval();n.load_state_dict(ck['network'])
 refs.append(n);w.network=n;w._fused_cache=None
 nets[tag]=w.inference_network()
def rollout(s,k,d,scale,count):
 control=ctl(k);rec=[]
 for j in range(count):
  pause_if_requested(torch.cuda.synchronize)
  inputs=w.network_inputs(s,s.candidate)
  dx,h=nets[d](**inputs)
  if d!=scale:
   _,hs=nets[scale](**inputs)
   dx=dx*(hs.log_scale-h.log_scale).exp()
   h=History(h.last_gradient,dx,hs.log_scale)
  res=w.evaluate_update(s,control,dx,h,compute_energy=False)
  w.accept(s,res)
  rec.append(torch.stack((grad(s).square().mean().sqrt(),s.history.last_update.square().mean().sqrt(),s.history.log_scale.exp().mean())))
 return torch.stack(rec).cpu().tolist()
for k in frames:
 out=here/f"{os.getenv('REP','')}frame{k}.json"
 if out.exists():continue
 table={}
 for tag in ['R','08','05']:
  s=load(k);start=rms(grad(s));prefix=rollout(s,k,tag,tag,30)
  for d,scale in ([('R','R'),('R','08'),('08','R'),('08','08')] if tag!='05' else [('05','05')]):
   branch=copy.copy(s);branch.history=s.history.clone();branch.candidate=s.candidate.clone()
   vals=prefix+rollout(branch,k,d,scale,170)
   curve=[start]+[a[0] for a in vals]
   table['/'.join([tag,d,scale])]=dict(curve=curve,step=[a[1] for a in vals],scale=[a[2] for a in vals])
   print(k,tag,d,scale,curve[30],np.median(curve[151:]),flush=True)
 out.write_text(json.dumps(table,allow_nan=False))
