from pathlib import Path
import sys
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
src=(root/'dualrun.py').read_text()
src=src.replace("outcsv=open(here/f'{checkpoint}_{seed}_{label}.csv'","outcsv=open(root/'normal_law'/f'over_steps_{label}.csv'")
src=src.replace(' idx=0',""" from enjade.model.data import TransitionPhase
 be=wb.backend
 def projections(d):
  sel=wb.sel
  a=torch.stack(be.trials)
  diff=torch.zeros_like(a)
  diff[sel[:,None],wb.idx[None,:],2]=d[:,:,2]
  def point(owner):
   for bind in owner.states[TransitionPhase.TRIAL_BIND]:bind()
   be.evaluate_native(owner,first=0,refresh=False)
  yi=[]
  for alpha in [0.,.5,.8,1.]:
   torch._foreach_copy_(be.trials,list((a-(1.-alpha)*diff).unbind(0)))
   wb.stage(point)
   g=-wb.force()
   yi.append((g[:,:,2].double()*d[:,:,2]).sum(1))
  return torch.stack(yi,1)
 obs=[]
 idx=0""")
src=src.replace('  with torch.no_grad():ok,finite,_,_=wb.run(sel,train=False)',"""  wb.sel.copy_(torch.tensor(sel,device='cuda'))
  pre=-wb.force()
  with torch.no_grad():ok,finite,_,_=wb.run(sel,train=False)
  post=-wb.force()
  if i<3:points=projections(dx)
  elif i==3:
   gproj=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(gproj,stream=torch.cuda.current_stream()):points=projections(dx)
   gproj.replay()
  else:gproj.replay()
  preV=(pre.double()*dx).sum(1)
  postV=(post.double()*dx).sum(1)
  restore=(-wb.force()-post).flatten(1).norm(dim=1)/(post.flatten(1).norm(dim=1)+1.e-20)
  obs.append(torch.cat([preV,postV,points,restore[:,None]],1))
  assert wb.valid(wb.force()).all()""")
src=src.replace(' send(digest.digest());',""" np.save(root/'normal_law'/f'over_{label}_{law}.npy',torch.stack(obs).cpu().numpy())
 send(digest.digest());""")
exec(compile(src,__file__,'exec'))
