from make import *
data=load('fb',train)
T=np.exp(data['v'][:,1:15,0,0])
out={}
for q in [20,50,80]:
 pivot=float(np.percentile(T,q))
 for delta in [.06,.12,.18,.24]:
  name=f'p{q}d{int(100*delta)}'
  u=modify(.85,.12);u['gain']=[pivot,delta]
  out[name]=u
  print(name,pivot)
Path('gain/fb_hinge.json').write_text(json.dumps(out))
