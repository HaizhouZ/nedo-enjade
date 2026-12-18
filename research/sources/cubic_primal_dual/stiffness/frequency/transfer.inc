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
  for mode in ['layer4','rotation','adjacent','noise']:
   unit=tests.get(mode,vert)
   for amp in ([1.] if mode in ('noise','adjacent') else [.5,1.,4.]):
    u=unit/rms(unit)
    pert=(u*amp*1.e-6).float()
    if mode=='noise':pert.zero_()
    branches=[]
    for sign in [-1,1]:
     fork.copy(True)
     trial[:n].copy_(origin+sign*pert)
     probegraph.replay()
     trace=[]
     for j in range(6):
      if j:graph.replay();valid()
      if j in (1,5):trace.append(trial[:n].double())
     branches.append(trace)
    for j,low,high in zip([1,5],*branches):
     diff=(high-low)*(.5e6/amp)
     result.append((k,j,mode,amp,float(rms(diff)),float((diff*u).sum()/n),diff.cpu().float().numpy()))
  fork.copy(True)
  if k%100==15:print(k,flush=True)
 with open(root/f'{tag}_extra.csv','w') as file:
  wr=csv.writer(file);wr.writerow('frame j mode amp gain projection'.split());wr.writerows(x[:-1] for x in result)
 np.save(root/f'{tag}_extra.npy',np.stack([x[-1] for x in result]))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
