from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'embed.py').read_text()
src=src[:src.index(' def stats(k,j):')]+"""
 from nedo.nn.network import node_features
 from nedo.state import History
 import csv
 other=LearnedOptimizer().cuda().eval()
 other.load_state_dict(torch.load('../cubic_al_embedded/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 arm=torch.zeros((),device='cuda',dtype=torch.long)
 store=torch.empty(5,n,device='cuda')
 def hybrid(*,gradient,history,pinned,graph):
  features,raw=node_features(gradient=gradient,history=history,pinned=pinned)
  hidden,dr=net.encode(features.flatten(0,1),graph)
  u=net.direction_head(hidden)[:,2]
  co,cd=other.encode(features.flatten(0,1),graph)
  ctrl=net.scale_controller(hidden.mean(0))
  log=(history.log_scale+ctrl).clamp_min(-20.)
  zz=dr[:,2]
  store.copy_(torch.stack([u,zz,cd[:,2],gradient[0,:,2],raw[0,:,2]]))
  sat=zz.abs()>=.99
  choices=torch.stack([zz,(u*1.5).tanh(),(zz*1.5).clamp(-1,1),1.5*zz,torch.where(sat,1.5*zz,zz),torch.where(~sat,1.5*zz,zz),zz])
  du=dr.clone()
  du[:,2]=choices.index_select(0,arm.view(1))[0]
  log=log.clone()
  log[:,:,2]+=(arm==6)*np.log(1.5)
  dx=log.exp()*du[None]
  return dx,History(raw,dx,log)
 net.forward=hybrid
 def actual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  lam=st[:,:3]
  act=(ids>=0)&(ids<n)&(wt!=0)
  r=-free.r[:n].double()
  r.index_add_(0,ids[act],(wt[:,:,None]*lam[:,None])[act])
  return r
 reset(605);step();step()
 cg=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(cg,stream=torch.cuda.current_stream()):step()
 ids={}
 with open(dest.parent/'head_FF.csv') as f:
  for t in csv.DictReader(f):
   if int(t['j'])==15:ids[int(t['frame'])]=int(float(t['id']))
 with open(dest/'dir_rep.csv','w',buffering=1) as f:
  wr=csv.writer(f); wr.writerow('arm frame j id R sz dz u d slope cd pre post peak_d frac99 satpower rmsd frac1power cfrac99 cpower pre99 post99 passnorm top1abs top1slope topsat ctop maxerr'.split())
  for run_id in range(3):
   for m,key in [(0,'base'),(2,'cap'),(3,'nocap'),(4,'sat'),(5,'non')]:
    for k in range(605,1201,10):
     reset(k)
     for j in range(1,16):
      if j==3:arm.fill_(m%7)
      elif j==4:arm.zero_()
      cg.replay()
      if j==15:
       assert status[0,2].item()==0 and not diag.any().item() and state.result[0].item()
       r=actual()
       u,v,c,pre,_=store.double()
       post=-state.force()[0,:,2].double()
       who=ids[k]
       sat=v.abs()>=.99
       z=state.hist.log_scale[0,0,2].exp()*1.e6
       dv=state.hist.last_update[0,who,2]*1.e6
       def share(x,g):return ((x*x*g).sum()/(x*x).sum().clamp_min(1.e-35))
       top=pre.abs().topk(max(1,n//100)).indices
       def stat():
        return torch.stack([r.norm()*1000/n**.5,z,dv,u[who],v[who],1-v[who]**2,c[who],pre[who],post[who],v[pre.abs().argmax()],sat.double().mean(),share(v,sat),v.square().mean().sqrt(),share(v,v.abs()==1),(c.abs()>=.99).double().mean(),share(c,c.abs()>=.99),share(pre,sat),share(post,sat),((1-v*v)*post).norm()/post.norm().clamp_min(1.e-35),v[top].abs().median(),(1-v[top]**2).median(),sat[top].double().mean(),c[top].abs().median(),(u.tanh()-v).abs().max()])
       wr.writerow([key+str(run_id),k,j,who,*stat().tolist()])
    print(key,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
