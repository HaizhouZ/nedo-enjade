from pathlib import Path
p=Path(__file__).resolve().parent
s=(p.parent/'modulation/normal.py').read_text().split(' # Apply changes')[0].replace("root=dest/'modulation'","root=dest/'isolate'")
body=(p/'body.inc').read_text()
s+=body[:body.index(' def modulate')]
s+="""
 arm=os.environ['ARM']
 assert arm in ['force','normalK','joint','full']
 def evaluate(scale):
  header[Field.normal_inverse].view(torch.float32).fill_(1./scale)
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
 def modulate(sign,eps):
  rows,B,V=slotdata()
  base=C[rows,8:17].clone()
  F,A=base[:,:3],base[:,3:]
  K=(A.double()*V).sum(1)
  original_rhs=rhs.clone()
  if sign==0:return torch.stack([K.square().mean().sqrt(),norm(K)*0,norm(K)*0])
  evaluate(100*(1+eps*sign))
  other=C[rows,8:17].clone()
  header[Field.normal_inverse].view(torch.float32).fill_(.01)
  assert torch.equal(rows,slotdata()[0])
  dH=other[:,3:].double()-A.double()
  dK=(dH*V).sum(1)
  if arm!='full':
   if arm=='force':C[rows,11:17]=A
   else:C[rows,11:17]=(A.double()+dK[:,None]*B).float()
  if arm=='normalK':
   C[rows,8:11]=F
   rhs.copy_(original_rhs)
  else:
   assert torch.equal(C[rows,8:11],other[:,:3])
  if arm=='force':assert torch.equal(C[rows,11:17],A)
  change=C[rows,11:17].double()-A.double()
  expected=dH if arm=='full' else (dK[:,None]*B if arm!='force' else torch.zeros_like(change))
  return torch.stack([K.square().mean().sqrt(),norm(change-expected)/norm(K),norm(change-expected)/norm(K)])
"""
s+=body[body.index(' start=int'):].replace('    assert torch.equal(init,rhs)','    if arm=="normalK":assert torch.equal(init,rhs)').replace('     assert torch.equal(zero[0],dx)','     if arm=="normalK":assert torch.equal(zero[0],dx)').replace("os.getenv('PREFIX','')+tag","'split_'+arm")
(p/'splitrun.py').write_text(s)
