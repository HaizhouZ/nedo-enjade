from probe import *
from collections import defaultdict
from nedo.train.runner import build_optimizers
from fb import load_train_config
import copy
def collect():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 torch.manual_seed(317)
 ck=torch.load('train/checkpoint.pt',map_location='cpu',weights_only=True)
 assert ck['step']==500000 and all(torch.equal(t,snapshot('F',500000)[k]) for k,t in ck['network'].items())
 rows=defaultdict(list)
 for r in csv.DictReader(open(dest/'forced_other_C.csv')):
  if int(r['step'])==500000:rows[r['source'],int(r['batch']),int(r['j'])].append(r)
 grads=[]
 for rep in range(2):
  sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True)
  keys=sorted(sampler.catalog)
  random.Random(317).shuffle(keys)
  for k,src in enumerate(reversed(keys)):
   sampler.rng.seed(317+rep*1000+k)
   for _ in range(5):
    try:
     with (area:=Area()):
      sampler.area=area
      samples=sampler.sample_batch(src,batch_size=8,max_attempts=32)
      net=LearnedOptimizer().cuda().train()
      net.load_state_dict(ck['network'])
      state=WorldBatch(samples,net,8)
     break
    except SampleExhausted:continue
   ids=list(range(8))
   for s in samples:s.probe.prepare(s.check['frame'])
   state.prepare(ids,ids)
   X=[]
   def hook(module,inp,y):
    X.append(y);y.retain_grad()
   handle=net.scale_head.register_forward_hook(hook)
   for j in range(1,6):
    X.clear()
    # use the training forward, freeze state-dependent feedback and retain its tape
    orig=torch.Tensor.backward
    def save(self,gradient,*args,**kw):
     return orig(self,gradient,retain_graph=True)
    torch.Tensor.backward=save
    try:state.step(True)
    finally:torch.Tensor.backward=orig
    assert state.result[:9].all() and len(X)==1
    if j<3:continue
    r=rows[src,rep,j]
    assert len(r)==8 and all(s.recorded_path.name==a['path'] and s.check['frame']==int(a['frame']) for s,a in zip(samples,r))
    pair=torch.tensor([[[float(t[key+'_'+q]) for q in 'xyz'] for t in r] for key in ['own','alt']],device='cuda')
    # Use the measured input to scale_head backward, including NormalizeBackward and tanh.
    logit=X[0]
    with torch.no_grad():
     raw=(-state.force()*state.hist.last_update).sum(1)
     back=torch.nn.functional.normalize(raw,dim=1,eps=1e-24)*(1-(logit.detach().reshape(8,3)/2).tanh().square())
     err=(back-pair[0]).abs().max().item()
     assert err<.02,err
    def pack():return torch.cat([p.grad.flatten() for p in state.params]).clone()/8
    g=pack()
    current=logit.grad.detach().clone().reshape(8,3)
    change=pair[1]-current
    diffs=[]
    for adj in [change*change.new_tensor([0,0,1]),change,-current]:
     torch._foreach_zero_([p.grad for p in state.params])
     logit.backward(adj.view_as(logit),retain_graph=True)
     diffs.append(pack())
    grads.append((src,rep,j,err,torch.stack([g,*diffs]).cpu()))
   print(src,rep,max(a[3] for a in grads),flush=True)
   X.clear();handle.remove();del state,samples,area,net,logit
   sampler.area=None;torch.cuda.synchronize();gc.collect()
 torch.save(grads,dest/'control_grads.pt')
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):collect()
