import feedback,numpy as np
import json,torch,gc,math
from pathlib import Path
from enjade.common import runtime as gpu
from training.distill_smcg import sample_at,make_curvature_head,RecordedRolloutSampler
import worker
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
target=Path(sys.argv[1])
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
def test(i,r):
 hz=300
 s=setup(sample_at,sampler,r['source'],Path(r['path']),r['frame'],exact,pcg_inner=100 if exact else None)
 assert not s.check['status']
 print("status",s.owner.integration.status.numpy()[0,:4],"free",int((~s.probe.fixed_np).sum()),flush=True)
 assert np.array_equal(s.probe.fixed_np,clip.pinned)
 out=[]
 if exact:
  s.owner.linesearch=None
 for name,(net,head) in nets.items():
  worker.M3_ENABLED=name=='m3'
  run,stage=worker.prepare_corrections(s,net,None,None,native_fb=True,smcg_exact=exact,full_graph=True,projection_head=None if exact else head)
  for rep in range(1):
   setup(s.probe.prepare,r['frame']);m={}
   n,_=run(s,200,diagnostics=m)
   a=[v[0] if math.isfinite(v[0]) else None for v in m['rms_curve'].values()]
   out.append(dict(i=int(i),hz=s.physics.hz,code=encode_dt(s.physics.hz,net.dt_encoding) if net.override_code is None else net.override_code,source=r['source'],model=name,rep=rep,initial=m['initial_rms'][0],curve=a,n=n,ok=bool(s.can_continue and n==200 and len(a)==200 and None not in a)))
  del run,stage
 torch.cuda.synchronize()
 (target/(i+'.tmp')).write_text(json.dumps(out,allow_nan=False));(target/(i+'.tmp')).replace(target/(i+'.json'))
 print(i,[o['n'] for o in out],flush=True)
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
 test('720',dict(source='sphere',frame=720,path='frame.npz'))
