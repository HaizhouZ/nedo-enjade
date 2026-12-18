"""Capture exactly the current and prior neural inputs and the actual proposal on a ring."""
from pathlib import Path
import os,sys
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'rotation'))
src=(home/'rotation/benchmark_scale_only.py').read_text()
src=src.replace('  def step():\n   state.step(False)',"""  op=state.local.contacts[o]
  anchor=state.backend.anchors[0]
  ring=60
  vecs=torch.zeros((ring,5,n,3),device='cuda')
  keys=torch.zeros((ring,17),device='cuda')
  def step():
   ix=meter.i.reshape(-1).long()
   index=ix%ring
   prev=op.x[:n].clone()
   case=state.hist
   g=-state.force()[0]
   old=case.last_gradient[0].clone()
   u=case.last_update[0].clone()
   ls=case.log_scale.flatten().clone()
   valid0=state.valid(-g[None])[0]
   state.step(False)
   actual=op.x[:n]-prev
   d=case.last_update[0]
   rms=op.rhs[:n].square().sum(-1).mean().sqrt()
   err=(actual-d).abs().max()
   lag=(op.x[:n]-anchor[:n]).norm(dim=-1).max()
   stats=torch.stack([ix[0].float(),valid0.float(),state.result[0],status[0,2].float(),diag.flatten()[0].float(),rms,err,lag,d.norm(dim=1).max(),actual.norm(dim=1).max(),(case.last_gradient[0]-g).abs().max()])
   keys.index_copy_(0,index,torch.cat([stats,ls,case.log_scale.flatten()])[None])
   vecs.index_copy_(0,index,torch.stack([g,old,u,d,actual])[None])""")
src=src.replace(' if trace_load:return',""" order=keys[:,0].argsort()
 torch.save(dict(keys=keys[order].cpu(),vecs=vecs[order].cpu(),neighbors=state.graph.neighbors.cpu(),row_ptr=state.graph.row_ptr.cpu(),mask=state.mask.cpu(),edges=state.edges.cpu(),last=k,error=error), 'sample.pt')
 return""")
src=src.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
sys.argv=[sys.argv[0],'500000','15','8','1800']
exec(compile(src,'<capture>','exec'))
