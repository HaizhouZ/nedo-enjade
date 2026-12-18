from pathlib import Path
import sys,torch,math,importlib.util,json,hashlib
import nedo.nn.network as official
base=Path(__file__).resolve().parent
root=base.parent.parent
lab=root/'cloud/lab'
sys.path.append(str(lab))
spec=importlib.util.spec_from_file_location('nedo.nn.legacy_fb',lab/'nedo/nn/network.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
official.make_scale_head=old.make_scale_head
from training.fb.m3 import M3,Window
from training.smcg_head import VertexHead
from training.smcg_step import projected_basis,projected_step
files={'m3':root/'cloud/mimo-64879983/step-500000.pt','mlp500':next((root/'outputs').glob('nedo-ad*/sampling*/mixed12*/step-500000.pt'))}
packed=torch.load(root/'cloud/f200/weights.pt',map_location='cpu',weights_only=False)
meta={};models={}
for k,p in files.items():
 ck=torch.load(p,map_location='cpu',weights_only=False)
 assert ck['step']==500000 and not packed[k][1]
 for part in ['network','curvature_head']:
  assert all(torch.equal(v,ck['ema'][part][n]) for n,v in packed[k][0][part].items())
 net=old.LearnedOptimizer(context_channels=1,direction_only=True)
 if k=='m3':
  net.memory=M3();del net.blocks[0].mlp
 head=VertexHead(96)
 net.load_state_dict(ck['ema']['network']);head.load_state_dict(ck['ema']['curvature_head'])
 net.cuda().eval().requires_grad_(False);head.cuda().eval().requires_grad_(False)
 models[k]=(torch.compile(net,fullgraph=True,dynamic=True,options={'triton.cudagraphs':False}),head)
 meta[k]=dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),step=ck['step'],parameters=sum(t.numel() for t in net.parameters()),config=ck['config'])
(base/'weights.json').write_text(json.dumps(meta,indent=2,default=str))
class Policy:
 def __init__(self,tag,b,n):
  self.net,self.head=models[tag];self.n=n
  self.mem=Window(b*n,'cuda') if tag=='m3' else None
  self.ctx=torch.full((b,1,1),math.log2(120/300)/2,device='cuda').expand(b,n,1)
  self.keep=torch.ones(b,1,1,dtype=torch.bool,device='cuda')
 def reset(self):
  if self.mem:self.mem.boundary([True]*len(self.ctx),[False]*len(self.ctx),self.n)
 def proposal(self,gradient,hist,pinned,graph,diag,mv):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   result=self.net(gradient=gradient,pinned=pinned,graph=graph,history=hist,node_context=self.ctx,local_curvature=diag,return_pooled=False,return_vertices=True,temporal=self.mem.args() if self.mem else None)
  d=result[0].float();u,v,second=projected_basis(d,hist.last_update)
  if self.mem:self.mem.advance(result[3],self.keep,self.n)
  if mv is None:return self.head.solve(u,v,second,-gradient,diag,result[2])
  return projected_step(u,v,second,gradient,mv(u),mv(v))
