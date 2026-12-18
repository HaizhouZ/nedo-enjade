from stable import *
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
out=[]
with torch.cuda.stream(stream):
 solver=Krylov(cap)
 for date in ['05','08']:
  for k in frames:
   s=load(k)
   s.candidate=torch.load(root/f'end-{date}-{k}-1000.pt',map_location=device,weights_only=True)
   s.collision_snapshot=w.detect(s.candidate)
   g=grad(s);a=[rms(g)]
   ref=json.load(open(root/f'long{date}-{k}.json'))[-1]
   for j in range(10):
    dx=solver.solve(system(s),g)
    slope=(dx*g).sum()
    base=s.candidate;snap=s.collision_snapshot
    start=max(0,int(np.ceil(np.log2(max(1.,float(norm(dx).max())/.002)))))
    for t in range(start,start+12):
     s.collision_snapshot=snap;s.candidate=base
     s.candidate=w._truncate(s,base+dx*(.5**t));g1=grad(s)
     if (g1*dx).sum()<=-.5*slope:break
    g=g1;a.append(rms(g))
   print(date,k,'%.4g'%ref,' '.join('%.4g'%a[i] for i in [0,1,5,10]),flush=True)
   out.append(dict(date=date,frame=k,original=ref,pcg=a))
(root/'switch.json').write_text(json.dumps(out))
