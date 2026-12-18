from pathlib import Path
src=Path(__file__).with_name('steps.py').read_text()
ref=(Path(__file__).resolve().parents[2]/'cubic_al/eval/legacy60/sensitivity/fork.py').read_text()
src=src[:src.index(' if len(sys.argv)<3:')]+ref[ref.index(' regions=['):ref.index(' def pcg_step():')]+"""
 print('MiB',sum(b for a,b in regions)/2**20)
 with open(here/f'branch_{tag}.csv','w',buffering=1) as fp:
  wr=csv.writer(fp);wr.writerow('frame j factor R dx0 grad'.split())
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   for j in range(1,16):
    if j not in (1,2,3,4,5,10,15):graph.replay();continue
    transfer(False)
    for a in [1.,.8,1.2,1.00000001]:
     if a!=1.:transfer(True)
     factor.fill_(a)
     graph.replay()
     assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
     d=state.hist.last_update[0]
     if a==1.:refd=d.clone()
     else: assert torch.equal(d,refd)
     wr.writerow([k,j,a,*torch.stack([residual(),d.norm()/n**.5*1e6,(-rhs.double()*d).sum()]).tolist()])
   if i%10==0:print(tag,k,flush=True)
\"\"\"+(here.parent/'cold.py').read_text().split("   file.flush()")[-1]
exec(compile(src,__file__,'exec'))
"""
exec(compile(src,__file__,'exec'))
