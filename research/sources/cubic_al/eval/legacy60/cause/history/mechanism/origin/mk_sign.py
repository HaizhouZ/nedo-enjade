from pathlib import Path
s=Path('dualrun.py').read_text().replace('from early import *','from early import *\nfrom branch import monitor')
s=s.replace('assert wb.n==1058','assert wb.n>0')
s=s.replace(' cfg,gen,net,opt,pool=setup()',""" cfg,gen,net,opt,pool=setup()
 source=os.environ.get('SOURCE','default')
 if source!='default':
  pool.queue=[source]
  pool.rotate()
  assert pool.source==source""")
s=s.replace('  def update():','  traces=torch.zeros((8,3,3),device="cuda")\n  trace=[]\n  def update():')
s=s.replace('   if label[1]==label[2]:out.backward(direct)\n   else:torch.autograd.backward([direction,scale],[direct*scale.detach(),(scalar*direction.detach()).sum(dim=1,keepdim=True)])',"""   # Keep the full direction VJP identical in all arms. Swap only the sign of vertical scale feedback, or everything except that sign.
   a=(ours*direction.detach()).sum(1,keepdim=True)
   b=(alt*direction.detach()).sum(1,keepdim=True)
   if label[2]=='S':
    w=a.clone();w[...,2]=torch.copysign(a[...,2],b[...,2])
   elif label[2]=='M':
    w=b.clone();w[...,2]=torch.copysign(b[...,2],a[...,2])
   elif label[2]==law:w=a
   else:w=b
   traces.copy_(torch.stack([a[:,0],b[:,0],w[:,0]],1)*scale.detach())
   torch.autograd.backward([direction,scale],[direct*scale.detach(),w])""")
s=s.replace("outcsv=open(here/f'{checkpoint}_{seed}_{label}.csv'","prefix=f'sign_{source}_{checkpoint}_{label}'\n  outcsv=open(here/f'{prefix}.csv'")
s=s.replace("   buf.append(info.clone())","   buf.append(info.clone());trace.append(traces.clone())")
s=s.replace('  net.forward=original',"""  np.savez(here/f'{prefix}.npz',trace=torch.stack(trace).cpu().numpy(),gain=gain.numpy())
  torch.save(dict(net=net.state_dict(),fixed=read()),here/f'{prefix}.pt')
  net.forward=original""")
Path('sign.py').write_text(s)
Path('signlaunch.py').write_text(Path('launch.py').read_text().replace('dualrun.py','sign.py'))
