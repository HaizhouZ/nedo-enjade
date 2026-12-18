from pathlib import Path
exec(Path(__file__).with_name('samepath.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' def metric(')]+"""
 def metric(prev,dd,nexts,frm):
  key,ids,wt,norm,p,L,F,K,c=prev
  keys,ids2,wt2,norm2,q,P,_,_,_=nexts
  code=lambda z:z[:,0]*4294967296+z[:,1]
  a,b=code(key).sort()
  r=torch.searchsorted(a,code(keys)).clamp_max(len(a)-1)
  match=(a[r]==code(keys))
  dx=dd[ids.clamp_min(0)].double()
  move=((dx*wt[:,:,None]).sum(1)*norm).sum(1)
  # local diagnostic only: use zero prior on final motion for cubic, compare actual old load
  return torch.stack([*key.T.double(),L,p*1e6,move*1e6,F,K,c],1)
 def terminal():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  lam=st[:,:3];nf=st[:,4:7]
  active=(ids>=0)&(ids<n)&(wt!=0)
  def scatter(force):
   return torch.zeros_like(rhs,dtype=torch.float64).index_add_(0,ids[active],(wt[:,:,None]*force[:,None])[active])
  bulk=-free.r[:n].double()
  a=bulk+scatter(lam)
  L=(lam*nf).sum(1)
  z=L.argmax()
  u=scatter(lam*(torch.arange(len(lam),device='cuda')==z)[:,None])
  v=a-u
  rms=lambda t:t.norm()*1000/n**.5
  key=view(h.keys)[0,:2].T[rows][z]
  # exact linear force decomposition, in mN^2 per vertex
  return torch.stack([key[0],key[1],L[z],rms(a),rms(u),rms(v),(u*v).sum()*1e6/n])
"""+src[src.index(' reset(605);step();step()'):]
src=src[:src.index("  with open(dest/f'paths_")]+"""
  with open(dest/f'witness_{law}{path}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('law path frame j key0 key1 L15 R single rest dot old p move F K c'.split())
   for i,k in enumerate(range(605,1201,10)):
    reset(k);prev=snapshot();log=[]
    for j in range(1,16):
     d=disp_array[i,j-1]
     actual[0].copy_(d)
     g2.replay()
     assert (trial[:n]-X[i,j-1]).abs().max().item()==0
     now=snapshot()
     log.append(metric(prev,full[0],now,k));prev=now
    term=terminal()
    for j,rows in enumerate(log):
     sel=(rows[:,:2]==term[:2]).all(1)
     if int(sel.sum())!=1:continue
     wr.writerow([law,path,k,j+1,*term.tolist(),*rows[sel][0,2:].tolist()])
    if i%15==0:print(law,path,k,flush=True)
  if path!=law:(cache/(path+'.pt')).unlink()
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
