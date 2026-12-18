 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def evaluate():
  be.evaluate_native(o,first=0,refresh=False)
  return rhs.double().clone()
 def rms(t):return float(t.double().norm()/n**.5)
 def read():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  return view(o.assembly.contact_inputs)[0,rows,8:11].double(),view(h.state)[0,rows,4:7].double()
 result=[]
 dest2=dest/'regularity'
 for k in range(615,1200,20):
  reset(k)
  for j in range(15):
   if j not in (0,4,9,14):
    graph.replay();continue
   assert not status[0,2].item() and not diag.any().item()
   original=trial[:n].clone()
   history=view(h.state).clone()
   ref=rhs.double().clone()
   zero=evaluate()
   shift=rms(zero-ref)
   g=state.force()
   dx,_=net(gradient=-g,history=state.hist,pinned=state.mask,graph=state.graph)
   d=dx[0].clone()
   z=packet()
   force0,norm=read()
   rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
   pkt=view(o.assembly.contact_inputs)[0,rows]
   ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
   delta=torch.zeros_like(trial)
   delta[:n]=d
   dp=-(delta[ids.clamp_min(0)].double()*wt[:,:,None]*norm[:,None,:]).sum((1,2))
   def at(v):
    trial[:n].copy_(original+v*d)
    out=evaluate()
    return out-zero
   entry=[]
   for v in (.125,.25,.5,1.0):
    minus=at(-v)
    plus=at(v)
    entry.append([k,j+1,v,shift,rms(d),rms(zero),rms(plus),rms(minus),rms(plus+minus)*.5,rms(plus-minus)*.5])
   force1,_=read()
   trial[:n].copy_(original)
   chk=evaluate()
   assert torch.equal(history,view(h.state))
   assert rms(chk-zero)<1.e-6,(k,j,rms(chk-zero))
   graph.replay()
   assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   err=rms(trial[:n]-(original+d))
   for a in entry:
    a.extend([rms(rhs.double()-ref),rms(rhs.double()-zero-plus),err])
    result.append(a)
   if tag=='fb':
    df=force1-force0
    fn=(df*norm).sum(1)
    dt=(df-fn[:,None]*norm).norm(dim=1)
    vals=torch.cat([z.double(),dp[:,None],fn[:,None],dt[:,None]],1)
    vals=vals[(z[:,3]>0)&(z[:,4]>0)]
    np.save(dest2/f'packet{k}_{j+1}.npy',vals.cpu().numpy().astype(np.float32))
  if k%100==15:print(tag,k,entry[-1],flush=True)
 with open(dest2/f'{tag}_rhs.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame step scale check d r0 forward backward even odd total refresh err'.split());wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
