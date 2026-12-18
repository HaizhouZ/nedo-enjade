"""Same GPU snapshot, repeated uncoupled replays. Measure where the first divergence appears."""
from pathlib import Path
import sys,os,csv
import fb
from enjade.common.fields import Field
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'rotation'))
src=(home/'rotation/benchmark_scale_only.py').read_text()
src=src.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
s=(home.parent/'nedo-fb-physical-time-500k/run/rotation/sensitivity/paired.py').read_text()
exec(s[s.index('def sub('):s.index("sub(' for k in range(first,count+1):")])
snap=" op=state.local.contacts[o]"+s.split("''' op=state.local.contacts[o]")[1].split(' scales=[25')[0]
sub(' for k in range(first,count+1):',snap+"""
 rhs=state.backend.outputs[o]
 def calc():
  return [v.clone() for v in (h.last_update,h.log_scale,op.x[:n],state.backend.anchors[0][:n],op.free.r[:n],rhs[:n],op.rhs[:n],op.inputs[3][0,:,:3])]
 names=['dx','logs','trial','anchor','bulk','presolve','balance','lambda']
 handle=open('repeat.csv','w')
 writer=csv.writer(handle)
 writer.writerow(['frame','run','outer','valid','rms_N']+[f'{key}_{metric}' for key in names for metric in ('maxabs','rel')])
 def branch(k):
  transfer(False)
  start_x=op.x.clone()
  first=[]
  for rep in range(5):
   transfer(True)
   assert torch.equal(start_x,op.x) and all(torch.equal(a,b) for a,b in zip(fields[:3],stash[:3]))
   for j in range(1,16):
    g2.replay()
    curr=calc()
    if rep==0:first.append(curr)
    errs=[]
    for u,v in zip(curr,first[j-1]):
     delta=u-v
     errs.extend([delta.abs().max(),delta.norm()/v.norm().clamp_min(1e-25)])
    writer.writerow([k,rep,j,*torch.stack([valid.float(),op.rhs[:n].square().sum(-1).mean().sqrt(),*errs]).tolist()])
  transfer(True)
  handle.flush()
  print('repeat',k,flush=True)
 for k in range(first,count+1):""")
sub('   else:g1.replay()', '   else:g1.replay()\n   if k in (602,650,700,725,735,745,750,755,760,765):branch(k)')
src=src[:src.index(' if trace_load:return')]+'''\n handle.close()\n'''+"\nif __name__=='__main__':"+src.rsplit("if __name__=='__main__':",1)[1]
sys.argv=[sys.argv[0],'500000','15','8','765']
exec(compile(src,'<repeat>','exec'))
