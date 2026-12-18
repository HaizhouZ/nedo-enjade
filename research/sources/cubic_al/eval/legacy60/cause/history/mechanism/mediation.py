from pathlib import Path
exec(Path(__file__).with_name('subset.py').read_text().rsplit('exec(compile',1)[0])
src=src.replace(' original=net.forward',' ref=torch.zeros(3,device="cuda")\n use=torch.zeros(3,device="cuda",dtype=torch.bool)\n original=net.forward').replace('  actual.copy_(d*factor)\n  return actual,History(hist.last_gradient,actual,hist.log_scale)','  scale=torch.where(use,ref,hist.log_scale)\n  actual.copy_(d*factor*(scale-hist.log_scale).exp())\n  return actual,History(hist.last_gradient,actual,scale)')
src=src.replace("subset_{law}","mediated_{law}").replace("  for arm in ['base','patch','rest','all','repeat','random']:", """  logs={}
  for arm,change,policy,axes in [('base',0,None,''),('rest',1,None,''),('block_z',1,'base','z'),('transplant_z',0,'rest','z'),('block_all',1,'base','xyz'),('transplant_all',0,'rest','xyz'),('transplant_xy',0,'rest','xy')]:
   logs[arm]={}""")
src=src.replace("    factor.fill_(1.)","    factor.fill_(1.)\n    use.zero_()\n    logs[arm][k]=[]")
src=src[:src.index("      if arm=='patch'")]+"""      if change:factor[0,~m,2]=1.5
     if j==4:
      factor.fill_(1.)
      if policy:
       use.copy_(torch.tensor([q in axes for q in 'xyz'],device='cuda'))
     if j>=4 and policy:ref.copy_(logs[policy][k][j-1])
     graph.replay()
     logs[arm][k].append(state.hist.log_scale.reshape(3).clone())
"""+src[src.index('     if j in [3,5,10,15]'):]
exec(compile(src,__file__,'exec'))
