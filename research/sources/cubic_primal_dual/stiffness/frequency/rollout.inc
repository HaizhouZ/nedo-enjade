 result=[]
 for k in range(615,int(os.getenv('END','1200')),20):
  reset(k)
  for _ in range(14):graph.replay()
  valid()
  fork.copy()
  origin=trial[:n].clone()
  rot=origin.double().clone()
  rot[:,0]=-origin[:,1];rot[:,1]=origin[:,0];rot[:,2]=0
  vert=torch.zeros_like(rot);vert[:,2]=1
  alt=modes[-2,0]*vert
  tests={'noise':vert,'rotation':rot,'adjacent':alt,'checker':vert*modes[51,0]}
  for m in range(5):
   shape=torch.cos((torch.arange(5,device='cuda',dtype=torch.double)+.5)*np.pi*m/5)
   tests[f'layer{m}']=shape.repeat_interleave(2601)[:,None]*vert
  for mode,s in tests.items():
   u=s/rms(s);pert=(1.e-6*u).float()
   if mode=='noise':pert.zero_()
   branches=[]
   for sign in [-1,1]:
    fork.copy(True)
    assert torch.equal(origin,trial[:n])
    trial[:n].copy_(origin+sign*pert)
    probegraph.replay()
    trace=[]
    for j in range(16):
     if j:graph.replay();valid()
     trace.append((trial[:n].double(),rhs.double()))
    branches.append(trace)
   for j,(low,high) in enumerate(zip(*branches)):
    diff=(high[0]-low[0])*.5e6
    projected=(diff*u).sum()/n
    off=diff-projected*u
    diff_rhs=(high[1]-low[1])*.5e3
    result.append((k,mode,j,torch.stack([rms(diff),projected,rms(off),rms(diff_rhs),rms(high[1])*1e3,rms(low[1])*1e3])))
  fork.copy(True)
  if k%100==15:print(tag,k,flush=True)
 vals=torch.stack([r[-1] for r in result]).cpu().tolist()
 with open(root/f'{tag}_rollout.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame mode j total projection other dg rhs_plus rhs_minus'.split())
  for a,b in zip(result,vals):wr.writerow([*a[:-1],*b])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
