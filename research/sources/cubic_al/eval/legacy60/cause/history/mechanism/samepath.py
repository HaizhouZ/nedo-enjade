from pathlib import Path
exec(Path(__file__).with_name('causal.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' reset(605);step();step()')]+"""
 import time
 cache=Path(os.environ['CACHE'])
 def snapshot():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  norm=st[:,4:7]
  key=view(h.keys)[0,:2].T[rows].long()
  K=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((K@norm[...,None]).squeeze(-1)*norm).sum(1)
  p=view(h.data)[0].T[rows,15].double()-((trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)*norm).sum(1)
  return key,ids,wt,norm,p,(st[:,:3]*norm).sum(1),(pkt[:,8:11].double()*norm).sum(1),kn,view(o.contact.compliance).reshape(-1)[rows].double()
 def metric(prev,dd,nexts,frm):
  key,ids,wt,norm,p,L,F,K,c=prev
  keys,_,_,_,q,P,_,_,_=nexts
  dx=dd[ids.clamp_min(0)].double()
  move=((dx*wt[:,:,None]).sum(1)*norm).sum(1)
  code=lambda z:z[:,0]*4294967296+z[:,1]
  a,b=code(key).sort()
  r=torch.searchsorted(a,code(keys)).clamp_max(len(a)-1)
  match=(a[r]==code(keys))
  I=b[r]
  # fixed contact frame prediction, compare against reprojected incoming force
  f=(F-K*move).clamp_min(0.) if law=='F' else 5e5*((L.clamp_min(0.)/5.e5).sqrt()+p-move).clamp_min(0.).square()
  keep=match&(P>.01)
  dom=P.argmax()
  error=(f[I]-P).abs()
  z=I[dom]
  return torch.stack([*read(),keys[dom,0],keys[dom,1],match[dom],L[z],p[z]*1e6,move[z]*1e6,F[z],K[z],f[z],P[dom],q[dom]*1e6,c[z],keep.sum(),error[keep].sum(),P[keep].sum()])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 # Matched proposal sequence starts at the identical frame. All contact state is endogenous.
 def generate():
  dt=[];pos=[]
  for k in range(605,1201,10):
   reset(k)
   for j in range(1,16):
    graph.replay()
    dt.append(actual[0].clone());pos.append(trial[:n].clone())
  return torch.stack(dt).view(60,15,n,3),torch.stack(pos).view(60,15,n,3)
 disp_array,X=generate()
 tmp=cache/(law+'.tmp')
 torch.save((disp_array.cpu(),X.cpu()),tmp)
 tmp.rename(cache/(law+'.pt'))
 enable=torch.ones(1,dtype=torch.bool,device='cuda')
 full=actual.new_zeros((1,len(trial),3))
 def advance():
  full[0,:n].copy_(actual[0])
  be.load_proposal(full,enable)
  be.advance(state.stage)
 reset(605);advance();advance()
 g2=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(g2,stream=torch.cuda.current_stream()):advance()
 for path in [law,'C' if law=='F' else 'F']:
  if path!=law:
   for _ in range(1200):
    if (cache/(path+'.pt')).exists():break
    time.sleep(.1)
   disp_array,X=torch.load(cache/(path+'.pt'),map_location='cuda',weights_only=True)
  with open(dest/f'paths_{law}{path}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('law path frame j poserr R rhs error g gL bulk normal deep nDeep Lmax pmax unused maxDz top1 unused2 status diag k0 k1 match old p_in move F_in K pred measured p_out c count sumerr sumload'.split())
   for i,k in enumerate(range(605,1201,10)):
    reset(k);prev=snapshot()
    for j in range(1,16):
     d=disp_array[i,j-1]
     actual[0].copy_(d)
     g2.replay()
     e=(trial[:n]-X[i,j-1]).abs().max()
     now=snapshot()
     vals=metric(prev,full[0],now,k)
     wr.writerow([law,path,k,j,e.item(),*vals.tolist()])
     assert vals[15]==0 and vals[16]==0
     prev=now
    if i%15==0:print(law,path,k,flush=True)
  if path!=law:(cache/(path+'.pt')).unlink()
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
