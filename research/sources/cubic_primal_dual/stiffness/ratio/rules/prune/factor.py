from prune import *
t=load('fb',train)
a=json.load(open('fb_drop.json'))['base']
c=np.array(a['controller'])
res={}
for beta in (.85,.97):
 for ex in ['free',.12]:
  if ex=='free':
   y=.5*np.log(t['G'][...,0,0]);z=t['v'][:,1:].reshape(-1,10,3)
   u=np.zeros_like(c);u[0]=beta;u[2]=c[2]
   for i in range(3):
    X=z[:,[0,1,3,4,5],i];m=X.mean(0);std=X.std(0).clip(.001)
    X=np.column_stack([np.ones(len(X)),(X-m)/std])
    wt=np.tile(np.where(np.arange(1,200)<15,10.,1.),len(train))
    target=(y[:,1:,i]-beta*np.log(t['sd'][:,1:,0])).ravel()
    b=np.linalg.solve((X.T*wt)@X+np.diag([0]+[.025*wt.sum()]*5),(X.T*wt)@target)
    u[1,i]=b[0]-m@(b[1:]/std);u[[3,4,6,7,8],i]=b[1:]/std
  else:u=np.array(ctrl(t,beta,ex))
  u[2]=c[2]
  res[f'b{int(beta*100)}g{ex}']={**a,'controller':u.tolist()}
Path('fb_factor.json').write_text(json.dumps(res))
