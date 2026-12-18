from pathlib import Path
s=Path(__file__).with_name('dualrun.py').read_text().replace(' idx=0',''' from bulk_energy import ClothBulkEnergy
 bulk=[ClothBulkEnergy(o,x,len(x)) for o,x in zip(wb.owners,wb.backend.trials)]
 observations=[]
 idx=0''')
s=s.replace('  if ismain:send(dx.cpu().numpy().tobytes())','''  if ismain:send(dx.cpu().numpy().tobytes())
  v=torch.from_dlpack
  per=[]
  for k in sel:
   o=wb.owners[k]
   h=o.contact.history
   rows=v(h.rows)[0,:int(v(o.integration.status)[0,1])].long();rows=rows[rows>=0]
   pkt=v(o.assembly.contact_inputs)[0,rows]
   ids=pkt[:,:4].contiguous().view(torch.int32).long()
   wt=pkt[:,4:8].double();norm=v(h.state)[0,rows,4:7].double()
   f=pkt[:,8:11].double()
   fn=(f*norm).sum(1,keepdim=True)*norm
   u=wb.backend.soft_steps[k].view(-1,3)
   # use actual NeDO proposals, not any scratch buffer after advance
   u=torch.zeros_like(wb.backend.trials[k]).index_copy(0,wb.idx,dx[len(per)])
   du=((u[ids.clamp_min(0)].double()*wt[:,:,None])*(ids>=0)[:,:,None]).sum(1)
   bulk[k].force_only()
   per.append(torch.stack([-(du*fn).sum(0),-(du*(f-fn)).sum(0),(u.double()*bulk[k].r.double()).sum(0)]))
  terms=torch.stack(per)
  total=(-wb.force().double()*dx.double()).sum(1)
  observations.append(torch.cat([terms,total[:,None]],1))
''')
s=s.replace(" send(digest.digest());"," torch.save(torch.stack(observations).cpu(),here/f'fullterms_{label}_{law}.pt')\n send(digest.digest());").replace("outcsv=open(here/f'{checkpoint}_{seed}_{label}.csv'","outcsv=open(here/f'fullterms_{label}.csv'")
exec(compile(s,__file__,'exec'))
