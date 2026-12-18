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
import stable as A
sys.path.append(str(here.parent.parent/'cloud/lab'))
from training.smcg_step import projected_basis,projected_step
from nedo.nn.network import MIN_LOG_SCALE
def action(sys,q):
 a,h,b,ix,ct=sys
 out=A.mul(a,q[0])
 for ind,block in [(A.F,h),(A.B,b),(ix,ct)]:
  if len(ind):
   x=q[0].index_select(0,ind.flatten()).reshape(len(ind),-1)
   out.index_add_(0,ind.flatten(),A.mul(block,x).reshape(-1,3))
 return out[None]
out=here.parent/'decrement/cubic'
def score(s):
 g=grad(s);sys0=A.system(s)
 x=pcg.solve(sys0,g)
 rel=(pcg.mv(x)+g).norm()/g.norm().clamp_min(1e-25)
 for _ in range(4):
  if rel.item()<1e-4:break
  for l in range(10):pcg.graph.replay()
  rel=(pcg.mv(x)+g).norm()/g.norm().clamp_min(1e-25)
 return [g.square().mean().sqrt().item(),float(-.5*(x.double()*g).sum()),rel.item()]
sys.path.insert(0,str(here.parent/'mamba_fixed'))
from policy import Policy,base
out=base/'cubic'
def diagonal(sys0):
 a,h,b,ix,ct=sys0
 diag=a.diagonal(dim1=-2,dim2=-1).clone()
 for idx,block in [(A.F,h),(A.B,b),(ix,ct)]:
  if len(idx):diag.index_add_(0,idx.flatten(),block.diagonal(dim1=-2,dim2=-1).reshape(-1,3))
 return diag[None]
def run():
 global pcg
 pcg=A.Krylov(A.cap)
 policies={t:Policy(t,1,len(m.rest)) for t in ['m3','mlp500']}
 for rep in range(5):
  for k in frames:
   s0=load(k);control=ctl(k)
   for meth in ['smcg','head']:
    for tag in np.roll(['m3','mlp500'],rep):
     dest=out/f'{tag}-{meth}-{k}-{rep}.json'
     if dest.exists():continue
     policy=policies[tag];policy.reset()
     s=copy.copy(s0);s.history=s0.history.clone();s.candidate=s0.candidate.clone()
     vals={0:score(s)}
     for j in range(1,201):
      pause_if_requested(torch.cuda.synchronize)
      inp=w.network_inputs(s,s.candidate)
      sys0=A.system(s)
      dx=policy.proposal(inp['gradient'],s.history,inp['pinned'],inp['graph'],diagonal(sys0),(lambda p:action(sys0,p)) if meth=='smcg' else None)
      if not torch.isfinite(dx).all() or dx.abs().max()>1.:
       print('failed',k,rep,tag,meth,j,flush=True);break
      hist=History(inp['gradient'],dx,s.history.log_scale)
      res=w.evaluate_update(s,control,dx,hist,compute_energy=False)
      w.accept(s,res)
      if j%10==0 or j>100:vals[j]=score(s)
     a=np.array(list(vals.values()))
     print(rep,k,meth,tag,len(a),a[:,2].max(),np.median(a[-50:,:2],0),flush=True)
     dest.write_text(json.dumps(vals,allow_nan=False))
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):run()
