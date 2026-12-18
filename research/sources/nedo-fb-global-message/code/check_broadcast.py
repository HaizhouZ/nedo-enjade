"""Evaluate the same checkpoint with or without query-specific variation in global messages."""
from pathlib import Path
import fb
import pd_validate
from learned_rms import LearnedOptimizer
import sys,os
step=int(sys.argv[1]); dest=Path('broadcast_checks')/str(step);dest.mkdir(exist_ok=True,parents=True)
class MeanOnly(LearnedOptimizer):
 def __init__(self,**kwargs):
  super().__init__(**kwargs)
  def avg(mod,args,output):
   return output.mean(0,keepdim=True).expand_as(output)
  # validation has exactly one mesh in each batch
  self.global_out.register_forward_hook(avg)
with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
 for mode in ['full1','mean1','full2','mean2']:
  pd_validate.LearnedOptimizer=MeanOnly if mode.startswith('mean') else LearnedOptimizer
  print(mode,flush=True)
  pd_validate.evaluate(Path(f'global_message/run/weights_{step:06d}.pt'),dest/(mode+'.json'))
