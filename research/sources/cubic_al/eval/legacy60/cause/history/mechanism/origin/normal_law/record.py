from pathlib import Path
import sys
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
exec((root/'decomposefull.py').read_text().replace("Path(__file__).with_name('dualrun.py')","(root/'dualrun.py')").split('exec(compile')[0])
s=s.replace(' observations=[]',""" from enjade.common.fields import Field
 observations=[];packets=[];counts=[];iterations=[]
 dlview=torch.from_dlpack
 mem=[]
 for o in wb.owners:
  I=dlview(o.integration.integers)[0];V=dlview(o.integration.scalars)[0]
  pl=o.plane.data;tab=dlview(pl.table)[0,0]
  n=len(dlview(o.integration.trial).view(-1,3))
  assert int(I[Field.contact_area_enabled])==0
  assert abs(int(I[Field.contact_normal_form]))==2
  assert tab[:3].tolist()==[0.,0.,1.]
  th=V[int(I[Field.collision_thickness]):][:n]
  q0=V[int(I[Field.old_q]):][:n*3].view(n,3)
  mem.append((I,V,pl,tab,th,q0))
""")
s=s.replace("   bulk[k].force_only()", """   I,V,pl,tab,th,q0=mem[k]
   inv=I[Field.fb_inverse].view(torch.float32)
   wi=I[Field.mesh_width].view(torch.float32)
   hdata=v(h.data)[0].T[rows]
   st=v(h.state)[0,rows]
   xpost=wb.backend.trials[k]
   point=(xpost[ids.clamp_min(0)]*wt.float()[:,:,None]).sum(1)
   depth=hdata[:,15]-(point*norm.float()).sum(1)
   incoming=(st[:,:3]*norm.float()).sum(1).clamp_min(0)
   comp=v(o.contact.compliance).reshape(-1)[rows]
   load=(f*norm).sum(1)
   damp=hdata[:,13]*(-(norm.float()*(point-hdata[:,:3])).sum(1)).clamp_min(0)
   key=v(h.keys)[0,:2].T[rows]
   def expand(z):return z.expand_as(depth)
   mesh=torch.stack([key[:,0],key[:,1],depth,incoming,comp,expand(inv),expand(wi),st[:,7],damp,load.float(),*(du*norm).float().T],1)
   pidx=torch.where(v(pl.active)[0,:,0]!=0)[0]
   lam=v(pl.state)[0,pidx,2,0].clamp_min(0.)
   pdepth=(tab[3]+th[pidx])-xpost[pidx,2]
   pc=v(pl.compliance)[0,pidx,0]
   width=I[Field.plane_width].view(torch.float32)
   da=tab[9]*(q0[pidx,2]-xpost[pidx,2]).clamp_min(0.)
   zero=torch.zeros_like(pc)
   plane=torch.stack([zero-1,pidx,pdepth,lam,pc,inv.expand_as(pc),width.expand_as(pc),zero+1,da,zero,zero,zero,u[pidx,2]],1)
   allrows=torch.cat([mesh,plane])
   counts.append(len(allrows));packets.append(allrows)
   iterations.append(pool.episodes[k].budget-pool.episodes[k].remaining+1)
   bulk[k].force_only()""")
s=s.replace('here/f\'fullterms_', 'root/"normal_law"/f\'fullterms_')
s=s.replace(" send(digest.digest());",""" np.savez(root/'normal_law'/f'packets_{label}_{law}.npz',counts=counts,j=iterations,rows=torch.cat(packets).cpu().numpy(),g=torch.stack(observations).cpu().numpy())
 send(digest.digest());""")
exec(compile(s,__file__,'exec'))
