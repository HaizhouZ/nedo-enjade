from pathlib import Path
src=Path(__file__).with_name('steps.py').read_text()
src=src.replace("  return d*factor,st","  return d*factor,History(st.last_gradient,d*factor,st.log_scale+factor.log())")
src=src[:src.index(' if len(sys.argv)<3:')]+"""
 with open(here/f'persist_{tag}.csv','w',buffering=1) as fp:
  wr=csv.writer(fp);wr.writerow('frame pulse factor j R scalez'.split())
  for i,k in enumerate(range(605,1201,10)):
   for at,a in [(0,1.),(1,.8),(2,1.2),(2,.8),(3,1.2),(3,.8),(4,1.2),(5,1.2),(0,1.00000001)]:
    reset(k)
    factor.fill_(1.)
    for j in range(1,16):
     if j==at and at:factor.fill_(a)
     graph.replay()
     if j==at:factor.fill_(1.)
     if j not in (5,10,15):continue
     if not state.result[0].item() or status[0,2].item() or diag.any().item():
      wr.writerow([k,at,a,j,'nan','nan']);break
     wr.writerow([k,at,a,j,residual().item(),state.hist.log_scale.flatten()[2].exp().item()*1e6])
   if i%10==0:print(tag,k,flush=True)
\"\"\"+(here.parent/'cold.py').read_text().split("   file.flush()")[-1]
exec(compile(src,__file__,'exec'))
"""
exec(compile(src,__file__,'exec'))
