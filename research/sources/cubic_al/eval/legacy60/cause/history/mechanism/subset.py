from pathlib import Path
exec(Path(__file__).with_name('causal.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' flags=torch.')] + """
 from nedo.nn.network import node_features
 actual=torch.empty((1,n,3),device='cuda')
 factor=torch.ones((1,n,3),device='cuda')
 original=net.forward
 def modified(**kw):
  d,hist=original(**kw)
  actual.copy_(d*factor)
  return actual,History(hist.last_gradient,actual,hist.log_scale)
 net.forward=modified
 def select():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double();nf=st[:,4:7]
  data=view(h.data)[0].T[rows].double()
  p=data[:,15]-((trial[ids.clamp_min(0)].double()*wt[:,:,None]).sum(1)*nf).sum(1)
  active=(ids>=0)&(ids<n)&(wt!=0)&(p[:,None]>.001)
  m=torch.zeros(n,device='cuda',dtype=torch.bool)
  m[ids[active]]=True
  return m
"""+src[src.index(' def read():'):src.index(' arms=')]+"""
 with open(dest/f'subset_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law arm frame j nverts gpatch patchR restR R rhs error g gL bulk normal deep nDeep Lmax pmax sz maxDz top1 ok status diag'.split())
  for arm in ['base','patch','rest','all','repeat','random']:
   for k in range(605,1201,10):
    reset(k)
    factor.fill_(1.)
    for j in range(1,16):
     if j==3:
      m=select()
      if arm=='patch':factor[0,m,2]=1.5
      if arm=='rest':factor[0,~m,2]=1.5
      if arm=='all':factor[0,:,2]=1.5
      if arm=='random':factor[0,torch.roll(m,113),2]=1.5
     if j==4:factor.fill_(1.)
     graph.replay()
     if j in [3,5,10,15]:
      metrics=read()
      rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
      pkt=view(o.assembly.contact_inputs)[0,rows]
      ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
      lam=view(h.state)[0,rows,:3].double()
      active=(ids>=0)&(ids<n)&(wt!=0)
      a=-free.r[:n].double()
      a.index_add_(0,ids[active],(wt[:,:,None]*lam[:,None])[active])
      g=-(rhs[m,2].double()*actual[0,m,2].double()).sum()
      wr.writerow([law,arm,k,j,int(m.sum()),g.item(),a[m].norm().item()/n**.5*1e3,a[~m].norm().item()/n**.5*1e3,*metrics.tolist()])
      assert metrics[14] and not metrics[15] and not metrics[16]
   print(law,arm,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
