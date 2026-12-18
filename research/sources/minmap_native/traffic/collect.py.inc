 for i in trials[:3]:
  reset(i)
  for j in range(15):graph.replay()
 torch.cuda.synchronize()
 steps=[0,15] if sphere else [0,15,30,40,50]
 def valid_check():
  assert not status[0,2].item() and not diag.any().item() and (pcg or state.result[0].item())
 if not sphere:
  ev=[torch.cuda.Event(enable_timing=True) for _ in steps]
  with open(base/(scene+mode+'_times.csv'),'w') as fp:
   writer=csv.writer(fp);writer.writerow(['i','pass']+steps[1:])
   for rep in range(2):
    for i in (trials if not rep else reversed(trials)):
     reset(i);ev[0].record()
     for k in range(1,len(steps)):
      for j in range(steps[k]-steps[k-1]):graph.replay()
      ev[k].record()
     ev[-1].synchronize();valid_check()
     writer.writerow([i,rep]+[ev[0].elapsed_time(e) for e in ev[1:]])
  print('Timing complete')
 if pcg:
  a=o.pcg.assembly
  assert o.pcg.residual_forwarding and o.pcg.inner==20
  assert view(a.rhs).dtype==torch.float32
  with open(base/(scene+mode+'_traffic.csv'),'w') as fp:
   writer=csv.writer(fp);writer.writerow('i outer nodes active blocks entries cached packed unique contacts'.split())
   for i in trials:
    reset(i)
    for j in range(1,steps[-1]+1):
     if j in (1,5,10,15,30,40,50):
      valid_check()
      bounds=array(a.bounds)//3
      m=bounds[-1]
      r=array(a.rows)[:4*m].reshape(-1,4)
      count=r[:,1]-r[:,0]
      cache=int(array(a.cache_control)[0])
      q=np.r_[0,count.cumsum()]
      sizes=np.diff(q[bounds])
      used=np.minimum(cache,sizes)
      # Map the compact traversal back to the row layout (which has unused capacity).
      ids=np.repeat((r[:,0]-q[:-1]),count)+np.arange(q[-1])
      refs=view(a.metadata)[:,1].index_select(0,torch.as_tensor(ids,device='cuda')).cpu().numpy()
      mask=(np.arange(q[-1])-np.repeat(q[bounds[:-1]],sizes))<cache
      assert used.sum()==mask.sum()
      packed=((refs[mask]&2)!=0).sum()
      active=(array(a.unit_size).reshape(-1,3)[:,0]==3).sum()
      unique=len(np.unique(refs>>2)) if j==15 else 0
      writer.writerow([i,j,m,active,len(sizes),q[-1],used.sum(),packed,unique,int(status[0,1])])
     graph.replay()
    valid_check()
  print('Rows complete')
