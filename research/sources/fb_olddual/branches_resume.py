import fb,torch,sys,csv
from enjade.common.fields import Field
@torch.no_grad()
def get(op):
 status,rows,keys,state,data,C,T,inp=op.inputs
 s=rows.flatten()[:int(status.flatten()[1])].long()
 s=s[s>=0]
 st=state.reshape(-1,8)[s].double()
 packet=inp.reshape(-1,20)[s]
 ids=packet[:,:4].contiguous().view(torch.int32).long()
 x=(op.x[ids.clamp_min(0)].double()*packet[:,4:8,None].double()).sum(1)
 D=data.reshape(-1,op.cap).T[s].double()
 N=st[:,4:7]
 L=(N*st[:,:3]).sum(1).relu()
 radius=L*D[:,12]
 ft=(st[:,:3]-N*L[:,None]).norm(dim=1)
 g=(x*N).sum(1)-D[:,15]
 q=op.i[0].view(torch.float32)[Field.fb_inverse].double()
 w=op.i[0].view(torch.float32)[Field.mesh_width].double()
 c=C.flatten()[s].double()
 valid=(c>0)&(st[:,7]>0)
 act=(L>1e-8)&(D[:,12]>0)
 # Well-separated interior and rim to exclude roundoff.
 rim=act&(ft>=.99*radius)
 inside=act&(ft<.95*radius)
 return s,keys.reshape(2,-1).T[s],valid,act,rim,inside,g+(q*c*L).clamp_max(w)<0,packet[:,8:11].double(),N,packet,D[:,12]
tag=sys.argv[1]
orig=fb.WorldBatch.run
file=open(f'branches/{tag}.csv','w',buffering=1);wr=csv.writer(file)
wr.writerow('step sample contacts matched activated deactivated rim_in in_rim gap_flip change_any change_force2 total_force2 raw_act projected previously_projected flip_proj'.split())
step=0
def run(self,selected,train=True):
 global step
 step+=1
 if step==1 and tag not in ('fresh','resume'):
  self.net.load_state_dict(torch.load('train/weights_'+tag+'.pt',map_location='cpu',weights_only=True)['network'])
 pre=[get(self.secants[i]) for i in selected]
 result=orig(self,selected,train)
 for ok,i,u in zip(result[0],selected,pre):
  if not ok:continue
  op=self.secants[i];v=get(op)
  if not len(u[0]) or not len(v[0]):
   wr.writerow([step,i,len(v[0])]+[0]*13);continue
  lookup=torch.full((op.cap,),-1,dtype=torch.long,device='cuda');lookup[u[0]]=torch.arange(len(u[0]),device='cuda')
  idx=lookup[v[0]]
  matched=(idx>=0)&(u[1][idx]==v[1]).all(1)&u[2][idx]&v[2]&((u[8][idx]*v[8]).sum(1)>.5)
  flips=[matched&z for z in [~u[3][idx]&v[3],u[3][idx]&~v[3],u[4][idx]&v[5],u[5][idx]&v[4],u[6][idx]!=v[6]]]
  changed=torch.stack(flips).any(0)
  df=(v[7]-u[7][idx]).square().sum(1)
  pkt=u[9]
  ids=pkt[:,:4].contiguous().view(torch.int32).long()
  dx=torch.zeros_like(self.backend.solver_steps[i]);dx[self.idx]=self.hist.last_update[i]
  delta=(dx[ids.clamp(0,len(dx)-1)].double()*pkt[:,4:8,None].double()).sum(1)
  K=pkt[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
  raw=u[7]-(K@delta[:,:,None]).squeeze(-1)
  load=(raw*u[8]).sum(1)
  act=(load>1.e-8)&(u[10]>0)&u[2]
  project=act&((raw-load[:,None]*u[8]).norm(dim=1)>load*u[10])
  prev=last.get(i)
  both=fl=0
  if prev is not None and prev[0]==id(self.episodes_ref[i]) and prev[1]==self.episodes_ref[i].remaining+1:
   tab=torch.full((op.cap,),-1,dtype=torch.long,device='cuda');tab[prev[2]]=torch.arange(len(prev[2]),device='cuda')
   ii=tab[u[0]]
   keep=(ii>=0)&(prev[3][ii]==u[1]).all(1)&prev[4][ii]&act
   both=int(keep.sum());fl=int((keep&(prev[5][ii]!=project)).sum())
  last[i]=(id(self.episodes_ref[i]),self.episodes_ref[i].remaining,u[0],u[1],act,project)
  wr.writerow([step,i,len(idx),*[int(a.sum()) for a in [matched,*flips,changed]],float(df[changed].sum()),float(df[matched].sum()),int(act.sum()),int(project.sum()),both,fl])
 return result
last={}
iterate=fb.Batch.iterate_and_backward
def bind(self,episodes,selected,**kw):
 self.pool.world.episodes_ref=episodes
 return iterate(self,episodes,selected,**kw)
fb.Batch.iterate_and_backward=bind
fb.WorldBatch.run=run
sys.argv=['fb.py',f'branches/probe_{tag}', '460100']
fb.main()
