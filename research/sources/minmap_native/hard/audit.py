from pathlib import Path
import sys
home=Path(__file__).resolve().parent
job=sys.argv[1]
native=job.startswith('FB')
solver=job.endswith('pcg')
path=home.parents[1]/'cubic_al/eval/legacy60/old.py' if native else home.parent/'cold.py'
src=path.read_text()
src=src[:src.index(' def stats(k,j):')]
if 'hard' in job:src=src.replace('fb_width=p.fb_width','fb_width=0.0')
src=src.replace(" pcg=False"," pcg=solver")
src+="""
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0]
 form=int(I[Field.contact_normal_form])
 width=I[Field.mesh_width].view(torch.float32).item()
 inv=I[Field.fb_inverse].view(torch.float32).item()
 if job.startswith('M50'):
  I[Field.fb_inverse].view(torch.float32).fill_(.02)
  inv=I[Field.fb_inverse].view(torch.float32).item()
 if 'hard' in job:assert width==0
 assert abs(form)==(1 if job.startswith('M') else 2)
 cub=job.startswith('C')
 off=int(I[Field.collision_thickness])
 pad=view(o.integration.scalars)[0,off:off+len(trial)].double()
 a=pad[:n].unique().tolist();b=pad[n:].unique().tolist()
 print(job,form,inv,width,a,b,'AL',I[Field.al_a].view(torch.float32).item() if hasattr(Field,'al_a') else '-',flush=True)
 assert len(a)==len(b)==1
 cap=0. if cub else width
 assert not o.contact.area_enabled
 def stats(k,j):
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long()
  rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  wt=pkt[:,4:8].double()
  s=view(h.state)[0,rows].double()
  normal=s[:,4:7]
  lam=s[:,:3]
  valid=(ids>=0)&(ids<n)&(wt!=0)
  r=-free.r[:n].double()
  r.index_add_(0,ids[valid],(wt[...,None]*lam[:,None])[valid])
  xw=(trial[ids.clamp_min(0)].double()*wt[...,None]).sum(1)
  separation=(normal*xw).sum(1)
  bias=view(h.data)[0,15,rows].double()
  depth=bias-separation
  thickness=(pad[ids.clamp_min(0)]*wt.abs()).sum(1)
  load=(normal*lam).sum(1).clamp_min(0.)
  compliance=view(o.contact.compliance).reshape(-1)[rows].double()
  shift=(inv*compliance*load).clamp_max(cap)
  hard=(load>1.e-8)&(shift>=cap)&(compliance>0)
  active=(load>1.e-8)
  over=(depth-cap).clamp_min(0.)
  # At a fixed point loaded rows require depth=shift; unloaded rows require depth<=0.
  law=torch.where(active,(depth-shift).abs(),depth.clamp_min(0.))
  pick=((ids>=n)&(wt!=0)).any(1)
  def top(v):return v.amax()*1e6
  vals=[r.norm()/n**.5*1e3,rows.numel()+r.new_zeros(()),active.sum(),hard.sum(),load.sum(),load[hard].sum(),
        top(depth),top(over),top((thickness-separation).clamp_min(0)),top(law),top(shift),
        top(torch.where(pick,over,0)),top(torch.where(~pick,over,0)),(over>1.e-6).sum(),(over>1.e-5).sum(),(over>1.e-4).sum(),
        top((bias-thickness-p.gap).abs()),(trial[n:]-targets[k]).abs().max()*1e6]
  return [k,j,*torch.stack(vals).tolist()]
 targets=torch.as_tensor(bodies,device='cuda')
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 keep=[0,1,5,10,15,20,25,30,35,40,45,50]
 save=[15,30,40,50]
 snapshots=torch.empty(len(save),60,len(trial),3,device='cuda')
 with open(home/f'{job}.csv','w',buffering=1) as file:
  wr=csv.writer(file)
  wr.writerow('frame j R_mN rows loaded hard loadN hardloadN depth over thickness_over law shift sphere_over cloth_over n1 n10 n100 bias_err target_err'.split())
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
   for j in range(51):
    if j: graph.replay()
    if j not in keep: continue
    assert not status[0,2].item() and not diag.any().item() and (pcg or not j or state.result[0].item()),(job,k,j)
    if j in save:snapshots[save.index(j),i].copy_(trial)
    wr.writerow(stats(k,j))
   if i%15==0:print(job,k,flush=True)
 np.savez(home/f'{job}.npz',x=snapshots.cpu().numpy(),pads=[a[0],b[0]],gap=p.gap,width=cap,steps=save)
 print(job,'complete',flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
  run('20' if solver else ('fb500' if native else '500000'))
"""
exec(compile(src,str(path),'exec'))
