from pathlib import Path
src=Path(__file__).with_name('embed.py').read_text()
s=src[:src.index(' def stats(k,j):')]+"""
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0]
 width=I[Field.mesh_width].view(torch.float32).item()
 inv=I[Field.fb_inverse].view(torch.float32).item()
 area_enabled=I[Field.contact_area_enabled].item()
 print('width inverse area form override',width,inv,area_enabled,I[Field.contact_normal_form].item(),I[Field.body_soft_contact_width].item(),flush=True)
 def dump(k,j):
  assert not status[0,2].item() and not diag.any().item() and (not j or state.result[0].item())
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  st=view(h.state)[0,rows];norm=st[:,4:7]
  data=view(h.data)[0].T[rows]
  y=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  dep=data[:,15]-(y*norm).sum(1)
  ns=((y-data[:,:3])*norm).sum(1)
  lam=(st[:,:3]*norm).sum(1).clamp_min(0.)
  c=view(o.contact.compliance).reshape(-1)[rows]
  area=view(o.contact.area_weight).reshape(-1)[rows] if area_enabled else torch.ones_like(c)
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  kn=((H@norm.double()[...,None]).squeeze(-1)*norm.double()).sum(1)
  fn=(pkt[:,8:11]*norm).sum(1)
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  hi=torch.where(wt!=0,ids,-1).amax(1)
  return key.cpu().numpy(),torch.stack([kn.float(),dep,lam,c,st[:,7],area,ns,data[:,13],fn,hi],1).cpu().numpy()
"""+src[src.index(' reset(605);step();step()'):src.index(" with open(dest/")]+"""
 folder=dest/'fbtrace'
 folder.mkdir(exist_ok=True)
 for i,k in enumerate(range(605,1201,10)):
  reset(k)
  np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
  kw=dict(width=width,inv=inv)
  for j in range(51):
   if j:graph.replay()
   if j in (0,1,3,5,10,15,30,50):
    kw['key'+str(j)],kw['v'+str(j)]=dump(k,j)
  np.savez(folder/f'{k}.npz',**kw)
  if i%10==0:print(k,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(s,__file__,'exec'))
