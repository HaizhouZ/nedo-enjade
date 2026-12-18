from pathlib import Path
s=Path(__file__).with_name('sensitivities.py').read_text().split('exec(compile(src')[0]
exec(s)
src=src.replace("for lab in ['F','C']:","for lab in ['F']:").replace("for t in [60000,70000,500000]:","for t in [500000]:")
src=src[:src.index("   data=")]+"""
   hard=np.where(np.isin(np.arange(605,1201,10),[745,805,825,845,855,1075,1095,1195]))[0]
   rest=np.setdiff1d(np.arange(60),hard)
   rng=np.random.default_rng(317)
   # Fixed gradient magnitude wrt log-scale; zeros to xy and direction. Unit per sample before tanh.
   dzero=move(torch.zeros_like(theta0))
   groups=[]
   def sample(idx):return J[idx].mean(0)
   def step(g):return move(g.float())-dzero
   A=sample(hard);B=sample(rest)
   for lab,g in [('hard',-A),('rest',B),('same',-(A+B)/2),('opposite',(B-A)/2),('reversed',(A-B)/2)]:
    groups.append([lab,0,step(g)])
   for i in range(64):
    ia=rng.choice(hard,4,replace=False);ib=rng.choice(rest,4,replace=False)
    a,b=sample(ia),sample(ib)
    for lab,g in [('balanced',(b-a)/2),('uniform',-(a+b)/2)]:
     groups.append([lab,i,step(g)])
   changes=torch.stack([z for _,_,z in groups]).double()
   y=changes@J.T*1.e6
   out=changes@(N+J).T*1.e6
   # verify direct FP64 forward on original and updated parameters
   labels=np.array([a for a,i,z in groups])
   np.savez(dest/'directed.npz',labels=labels,scale=y.cpu().numpy(),output=out.cpu().numpy(),hard=hard,rest=rest)
   print('gradient norm ratio',float((B-A).norm()/(A+B).norm()))
   print('norms',changes.norm(dim=1)[:5])
   params=[dzero]+[(dzero+v.float()) for v in changes[:5]]
""" +Path(__file__).with_name('controls.py').read_text().split(' print(\'linear means\'')[1].split('\n',1)[1].split(' ref=readout')[0]+"""
 raw=torch.stack([readout(v) for v in params])
 actual=(raw[1:]-raw[:1])*1.e6
 print('max err',float((actual-y[:5]).abs().max()))
 np.save(dest/'direct_actual.npy',actual.cpu().numpy())
if __name__=='__main__':main()
"""
exec(compile(src,__file__,'exec'))
