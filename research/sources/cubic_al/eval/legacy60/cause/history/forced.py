from probe import *
import time
cache=Path(os.environ['CACHE'])
def force_test(sampler,family,bid,wr,ck):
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
 def trial():
  return torch.stack(be.trials).index_select(1,state.idx)
 saved=torch.zeros((bsz,3),device='cuda')
 logits=torch.zeros_like(saved)
 def hook(module,inp,y):
  logits.copy_(y.detach().view(-1,3))
  def grab(v):saved.copy_(v.detach().view(-1,3))
  y.register_hook(grab)
 handle=net.scale_head.register_forward_hook(hook)
 def step():
  state.step(True)
  return torch.cat((state.hist.last_update,trial(),(1-torch.tanh(logits/2).square())[:,None],saved[:,None],state.result[:bsz,None,None].expand(-1,1,3)),1)
 net.load_state_dict(next(iter(ck.values())))
 reset();step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):out=step()
 payload={}
 for st,weights in ck.items():
  net.load_state_dict(weights)
  reset()
  data=[]
  for j in range(5):
   graph.replay();data.append(out.clone())
  payload[str(st)]=torch.stack(data).cpu().numpy()
 assert all(np.all(x[:,:,-1,:]==1) for x in payload.values())
 fn=lambda m:cache/f'{m}_{family}_{bid}.npz'
 tmp=fn(law).with_suffix('.pending.npz')
 np.savez(tmp,meta=meta,**payload);tmp.rename(fn(law))
 other='F' if law=='C' else 'C'
 for _ in range(600):
  if fn(other).exists():break
  time.sleep(.1)
 enabled=torch.ones(bsz,dtype=torch.bool,device='cuda')
 full=out.new_zeros((bsz,len(be.trials[0]),3))
 def advance():
  be.load_proposal(full,enabled)
  be.advance(state.stage)
  rhs=state.force()
  return -rhs,trial(),state.valid(rhs)
 reset();advance();advance()
 g2=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(g2,stream=torch.cuda.current_stream()):post,pos,valid=advance()
 with np.load(fn(other)) as f:
  assert np.array_equal(f['meta'],np.array(meta))
  for st in ck:
   reset()
   for j,t in enumerate(torch.from_numpy(f[str(st)]).cuda()):
    dx=t[:,:state.n];full.index_copy_(1,state.idx,dx)
    g2.replay()
    raw=(post.double()*dx.double()).sum(1)
    adj=raw/raw.norm(dim=-1,keepdim=True).clamp_min(1e-24)*t[:,-3]
    e=(pos-t[:,state.n:2*state.n]).abs().flatten(1).amax(1)
    arr=torch.cat([valid[:,None],e[:,None],t[:,-2],adj,raw],1).tolist()
    for i,row in enumerate(arr):wr.writerow([other,st,*meta[i],j+1,*row])
 fn(other).unlink()
 handle.remove();torch.cuda.synchronize()
 print(family,bid,flush=True)
def main():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 torch.manual_seed(317)
 ck={st:snapshot(law,st) for st in [200000,300000,400000,500000]}
 with open(dest/f'forced_other_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('trajectory step source batch path frame key j valid pos_err own_x own_y own_z alt_x alt_y alt_z raw_x raw_y raw_z'.split())
  for rep in range(2):
   sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True)
   keys=sorted(sampler.catalog)
   random.Random(317).shuffle(keys)
   for k,src in enumerate(reversed(keys)):
    sampler.rng.seed(317+rep*1000+k)
    for _ in range(5):
     try:force_test(sampler,src,rep,wr,ck);break
     except SampleExhausted:print('retry',src,flush=True)
    sampler.area=None;torch.cuda.synchronize();gc.collect()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
