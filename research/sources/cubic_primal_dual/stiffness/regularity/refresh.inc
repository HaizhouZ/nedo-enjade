 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def table():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  f=pkt[:,8:11].double()
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  wt=pkt[:,4:8].double()
  assert len(key.unique())==len(key)
  return key,f,ids,wt
 def scatter(a,mask):
  key,f,ids,wt=a
  i=(ids>=0)&(ids<n)&(wt!=0)&mask[:,None]
  r=torch.zeros((n,3),dtype=torch.double,device='cuda')
  r.index_add_(0,ids[i],(wt[:,:,None]*f[:,None])[i])
  return r
 def rms(x):return float(x.double().norm()/n**.5)
 result=[]
 for k in range(615,1200,20):
  reset(k)
  for j in range(1,16):
   if j not in (1,5,10,15):graph.replay();continue
   a=table();prev=rhs.double().clone()
   free.force_only();bulk=free.r[:n].double().clone()
   graph.replay()
   assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   b=table()
   free.force_only();db=bulk-free.r[:n].double()
   keys,ix=torch.sort(a[0])
   loc=torch.searchsorted(keys,b[0]).clamp_max(len(keys)-1)
   live=(keys[loc]==b[0])
   prior=ix[loc[live]]
   old=torch.zeros_like(a[0],dtype=torch.bool);old[prior]=True
   change=scatter(b,~live)-scatter(a,~old)
   persist=scatter(b,live)-scatter(a,old)
   delta=rhs.double()-prev
   check=rms(delta-db-change-persist)
   assert check<2e-6,check
   u=b[1][~live].square().sum()+a[1][~old].square().sum()
   v=(b[1][live]-a[1][prior]).square().sum()
   result.append([k,j,int((~live).sum()),int((~old).sum()),int(live.sum()),float(u/(u+v)),rms(change),rms(persist),rms(db),rms(delta),check])
 with open(dest/'regularity'/f'{tag}_refresh.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame step new lost kept changed_share changed_rms kept_rms bulk_rms dg check'.split());wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
