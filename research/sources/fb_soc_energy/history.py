import numpy as np,glob,csv
seed=np.load('contact3/rollout/settled.npz')['q'][:13005]
w=csv.writer(open('fb_soc_energy/eval/history.csv','w'));w.writerow('path same_start outer angle1133 angle1200 final slip load gap_pct'.split())
for path in sorted(glob.glob('*/**/*_settled.npz',recursive=True) if False else glob.glob('*/rollout/*_settled.npz')+glob.glob('*/eval/*_settled.npz')+glob.glob('*/eval/*k/*_settled.npz')):
 if 'PCG' in path and 'contact3' not in path:continue
 try:
  d=np.load(path)
  if 'trial' not in d:print('no trial',path,d.files);continue
  t=d['trial'][599:]
  if len(t)<534:continue
  t[0]=d['q'][599]
  same=np.array_equal(t[0],seed)
  q=t.reshape(-1,5,2601,3);z=q[...,0].astype(float)+1j*q[...,1];phi=np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0)).mean(1)
  a=d['metrics'][600:1133,-1,0].astype(float);s=a.sum(0)
  vals=[phi[533],phi[600] if len(phi)>600 else np.nan,phi[-1],s[5]/s[1],s[1]/533,100*(1+s[9]/(.6*s[5]))]
  w.writerow([path,same,a.shape and d['metrics'].shape[1],*vals]);print(path,same,d['metrics'].shape[1],np.round(vals,3),flush=True)
 except Exception as e:print(path,str(e)[:80])
