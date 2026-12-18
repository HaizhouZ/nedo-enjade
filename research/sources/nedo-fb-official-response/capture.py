"""Capture the original trial and dL/dd of Q plus post-trial SOC-FB. No backprop through search."""
import os
from pathlib import Path
base=Path(os.environ['OUT'])
s=(base/'original805.py').read_text()
s=s.replace('  state.search=NativeSearch(o,probe)', '''  from training.enjade_matrix import apply_cloth_matrix_views
  class Capture(NativeSearch):
   def __call__(self,full):
    b=state.force()[0].clone()
    applied=super().__call__(full)
    ad=apply_cloth_matrix_views(self.views,applied[0],(self.diag==0).all().int().view(1))
    self.linear=ad[:n]-b
    return applied
  state.search=Capture(o,probe)''')
s=s.replace('  def step():state.step(False)', '''  def step():
   state.step(False)
   op.apply(op.g,op.eq_seed,3)
   state.cot=state.search.linear+op.g[:n]''')
s=s.replace("dest/'history805.csv'","dest/'captured805.csv'")
s=s.replace('    records.append(row+', '''    if j>=11:
     torch.save(dict(g=g.cpu(),last=last.cpu(),dx=dx.cpu(),log_scale=h0.cpu(),
                 linear=state.search.linear.cpu(),seed=state.cot.cpu(),alpha=alpha,pinned=state.mask.cpu(),edges=state.edges.cpu()),Path(os.environ['OUT'])/'data'/f'seed_{j}.pt')
    records.append(row+''')
s=s.replace('    last=h.last_gradient','    h0=h.log_scale.clone()\n    last=h.last_gradient.clone()').replace('    dx=h.last_update','    dx=h.last_update.clone()')
exec(compile(s,'capture-old-805','exec'))
