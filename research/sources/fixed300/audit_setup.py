import feedback,numpy as np
import json,torch,gc,math
from pathlib import Path
from enjade.common import runtime as gpu
from training.distill_smcg import sample_at,make_curvature_head,RecordedRolloutSampler
import audit_worker as worker
torch.manual_seed(42)
torch.set_float32_matmul_precision('high')
from sphere import clip
from types import SimpleNamespace
sampler=SimpleNamespace(cache=lambda *args:clip)
a=np.load('../fb_sphere/frame.npz')
clip.state=a['q'],a['v'],a['y']
assert clip.state[0][:13005,2].min()<.1
nets={}
from dt_encoding import checkpoint_encoding,encode_dt
import sys
target=Path('diagnosis')
target.mkdir(exist_ok=True)
exact='exact' in target.name
models=[]
for kind in ['plain']:
 w=torch.load('online/checkpoint.pt',map_location='cpu',weights_only=False)['ema']
 models.append((kind,w,None))
for name,w,code in models:
 raw=False
 worker.M3_ENABLED=name=='m3'
 net=worker.CompiledNetwork(bf16=True,scale_head=False)
 net.kind='step';net.odd=name=='odd'
 net.dt_encoding=checkpoint_encoding(w);net.override_code=code
 net.original.load_state_dict(w['network']);net.original.requires_grad_(False)
 net.smcg_supervision='vertex';net.smcg_raw_basis=raw
 head=make_curvature_head('vertex',net.original.width).cuda().requires_grad_(False)
 head.load_state_dict(w['curvature_head']);head.predict=torch.compile(head.solve,fullgraph=True,dynamic=True)
 nets[name]=net,head
def setup(fn,*args,**kw):
 torch.cuda.synchronize()
 with torch.cuda.stream(torch.cuda.default_stream()),gpu.stream(default_gpu):
  val=fn(*args,**kw)
  torch.cuda.synchronize()
 return val
default_gpu=gpu.current_stream()
