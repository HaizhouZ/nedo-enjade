from evaluate import *
from fb import Area,RecordedRolloutSampler,SampleExhausted
import os, gc, csv, dataclasses,hashlib,random
from pathlib import Path
dest=Path(__file__).resolve().parent
models={'F':'cubic_al_control_fb','C':'cubic_al_embedded'}
law='F' if Path.cwd().name.endswith('_fb') else 'C'
def snapshot(src,step):
 path=Path('..')/models[src]/'train'/('initial.pt' if not step else f'weights_{step:06d}.pt')
 return torch.load(path,map_location='cpu',weights_only=True)['network']
def probe(sampler,family,bid,wr,ck):
 bsz=8
 sampler.area=Area()
 with sampler.area:
  samples=sampler.sample_batch(family,batch_size=bsz,max_attempts=32)
  net=LearnedOptimizer().cuda().train()
  state=WorldBatch(samples,net,bsz)
 be=state.backend
 ids=list(range(bsz))
 meta=[]
 for s in samples:
  clip=s.probe.clip
  a=hashlib.sha256()
  for v in clip.timestep(s.check['frame'],1/300):a.update(np.ascontiguousarray(v).tobytes())
  a.update(str(dataclasses.asdict(s.physics)).encode())
  a.update(str(clip.fb_scale).encode())
  meta.append([family,bid,s.recorded_path.name,s.check['frame'],a.hexdigest()[:20]])
 def reset():
  for s in samples:s.probe.prepare(s.check['frame'])
  state.prepare(ids,ids)
 saved=torch.zeros((bsz,3),device='cuda')
 logits=torch.zeros_like(saved)
 def hook(module,inp,y):
  logits.copy_(y.detach().view(-1,3))
  def grab(v):saved.copy_(v.detach().view(-1,3))
  y.register_hook(grab)
 handle=net.scale_head.register_forward_hook(hook)
 def step():
  last=state.hist.log_scale[:,0].clone()
  state.step(True)
  grad=-state.force()
  sc=state.hist.log_scale[:,0]
  raw=(grad.double()*state.hist.last_update.double()).sum(1)
  ng=raw/raw.norm(dim=-1,keepdim=True).clamp_min(1e-24)
  der=1-torch.tanh(logits/2).square()
  check=(ng*der-saved).norm(dim=-1)
  return torch.cat([state.result[:bsz,None],state.result[bsz].expand(bsz,1),state.result[bsz+1:2*bsz+1,None],raw,ng,saved,der,(sc-last).exp(),sc.exp()*1e6,check[:,None]],1)
 net.load_state_dict(ck[law,100000])
 reset();step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):out=step()
 for (who,st),weights in ck.items():
  net.load_state_dict(weights)
  reset()
  data=[]
  for j in range(5):
   graph.replay();data.append(out.clone())
  y=torch.stack(data).cpu().numpy()
  for i in range(bsz):
   for j in range(5):
    wr.writerow([law,who,st,*meta[i],j+1,*y[j,i]])
    if not y[j,i,0] or not y[j,i,1]:break
 handle.remove()
 torch.cuda.synchronize()
 print(family,bid,state.n,round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
def main():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 torch.manual_seed(317)
 ck={(m,st):snapshot(m,st) for m in [law,('C' if law=='F' else 'F')] for st in [10000,20000,50000,100000,200000,300000,400000,500000]}
 with open(dest/f'train_replay_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law model step source batch path frame key j valid finite rms'.split()+[v+'_'+q for v in ('raw','unit','back','slope','gain','um') for q in 'xyz']+['err'])
  for rep in range(int(os.environ.get('REPS','2'))):
   sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True)
   keys=sorted(sampler.catalog)
   random.Random(317).shuffle(keys)
   for k,src in enumerate(reversed(keys)):
    sampler.rng.seed(317+rep*1000+k)
    for _ in range(5):
     try:probe(sampler,src,rep,wr,ck);break
     except SampleExhausted:print('retry',src,flush=True)
    sampler.area=None;torch.cuda.synchronize();gc.collect()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
