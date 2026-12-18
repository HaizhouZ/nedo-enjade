from audit_setup import *
from training.enjade_dual_training import NativeDualTraining
from training.enjade_matrix import apply_cloth_matrix
from training.smcg_step import projected_basis,projected_step
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
def norm(x):return x.norm()
def cos(x,y):return float((x*y).sum()/(norm(x)*norm(y)))
def rms(x):return float(x.square().mean().sqrt())
def err(a,b):return float(norm(a-b)/norm(b))
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
 s=setup(sample_at,sampler,'sphere',Path('frame.npz'),720,True,pcg_inner=100)
 assert not s.check['status']
 o=s.owner;ls=o.linesearch;o.linesearch=None
 b=NativeDualTraining([o],quadratic=True)
 path=torch.load('diagnosis/path.pt',map_location='cuda',weights_only=True)
 idx=torch.tensor(np.flatnonzero(~clip.pinned),device='cuda')
 rhs=b.baseline_rhs[0]
 def force():return rhs[idx]
 def expand(x):return torch.zeros_like(rhs).index_copy_(0,idx,x)
 def A(x):return apply_cloth_matrix(o.assembly.data,expand(x))[idx]
 def valid():
  assert not int(o.integration.status[0,2].item()) and not o.assembly.data.diagnostic.numpy().any()
 delta=torch.zeros_like(rhs)
 def advance():
  b.soft_steps[0].copy_(delta);b.solver_steps[0].copy_(delta)
  o._reset_predictor(False);o.finish_outer();o.prepare_outer(0)
 def reset():
  setup(s.probe.prepare,720);o.assemble_outer(1)
 reset();delta.copy_(expand(path[0,3]));advance();valid()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=stream):advance()
 proposals=torch.zeros((len(path),*rhs.shape),device='cuda')
 proposals[:,idx]=path[:,3]
 def replay(j):
  reset()
  for p in proposals[:j]:
   delta.copy_(p);graph.replay()
  valid()
 def step(p):
  delta.copy_(expand(p));graph.replay();valid()
  return force()
 def pcg():
  f=force()
  o._reset_predictor(False);o.pcg.solve();valid()
  x=b.soft_steps[0][idx]
  return x,err(A(x),f)
 def projected(d,old,f):
  u,v,second=projected_basis(d[None],old[None])
  return projected_step(u,v,second,-f[None],A(u[0])[None],A(v[0])[None])[0]
 rows=[]
 for k in [1,5,20,50,100,200]:
  j=k-1;pre,d,old,p,post=path[j]
  replay(j);f=force()
  x,lin=pcg()
  qgrad=f-A(p)
  r=dict(k=k,pre=rms(f),post=rms(post),step_rms=rms(p),pcg_rms=rms(x),replay_pre=err(f,pre),linear_error=lin,step_vs_pcg=cos(p,x),post_vs_pcg_gap=cos(post,x-p),post_vs_frozen=cos(post,qgrad),post_vs_pre_pcg=cos(post,x))
  # Compare the training signal and a PCG target after the actual SMCG VJP.
  d=d.detach().requires_grad_()
  y=projected(d,old,f)
  sig=-worker.native_fb_gradient(post[None],torch.zeros(len(d),dtype=torch.bool,device='cuda'),torch.ones(1,dtype=torch.bool,device='cuda'))[0]
  def pull(g):return torch.autograd.grad(y,d,g,retain_graph=True)[0]
  raw=pull(sig)
  r.update(projection_error=err(y.detach(),p),raw_vs_pcg_target=cos(raw,pull(x-p)),raw_vs_frozen=cos(raw,pull(qgrad)))
  d=d.detach()
  def gain(z):return float((f*z).sum()-.5*(z*A(z)).sum())
  r.update(frozen_vs_pcg_gap=cos(qgrad,x-p),qratio=gain(p)/gain(x),step_frac=float(norm(p)/norm(x)),qgain=gain(p),pcggain=gain(x))
  # Compare gradients in the A^{-1} metric using native PCG100 on the identical linear operator.
  # The primal error is x-p. Solve A z = post on that operator.
  o.pcg.history.zero_()
  rhs.copy_(expand(post))
  z,l=pcg()
  r.update(preconditioned_vs_gap=cos(z,x-p),preconditioned_linear_error=l)
  rows.append(r)
  print(k, *(round(r[key],6) for key in ['frozen_vs_pcg_gap','post_vs_pcg_gap','preconditioned_vs_gap','qratio','step_frac','preconditioned_linear_error']),flush=True)
  Path('diagnosis/curvature.json').write_text(json.dumps(rows,indent=2))
