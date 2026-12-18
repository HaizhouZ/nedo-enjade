from recover import *
out=base/'tangent';out.mkdir(exist_ok=True)
def calc(p,file,j):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 def h(d):return (K@d[:,:,None]).squeeze(-1)
 def unit(x):return x/norm(x).clamp_min(1e-25)[:,None]
 def mul(v,a):return v*a[:,None]
 a,b=rel(p['dx']),rel(p['alt']);at,bt=tan(a),tan(b);an,bn=a-at,b-bt
 R0=mu*dot(p['st'][:,:3].double(),n).relu();ct=p['ct'].double().mean(1)
 x={};x['f']=u[:,0]*0+int(file.stem.split('_')[0]);x['j']=u[:,0]*0+j
 x.update(R0=R0,slip0=norm(u)*300,F=norm(tan(F)),cos=dot(unit(at),unit(bt)),K=(K.diagonal(dim1=1,dim2=2).sum(1)-dot(n,h(n)))/2,
      normalLeak=norm(tan(h(an))),alpha=u[:,0]*0+p['alpha'])
 def ev(name,d):
  t0=tan(d);z=F-h(d);R=mu*dot(z,n).relu();raw=tan(z);T=mul(unit(raw),t.minimum(norm(raw),R));v=300*(u+t0);speed=norm(v)
  A=R*speed;gap=A+dot(T,v);s=speed/300;slack=ct*(R-norm(T)).relu()
  phi=s+slack-t.hypot(s,slack)
  for key,val in dict(R=R,raw=norm(raw),ft=norm(T),speed=speed,cap=A,gap=gap,phi=phi*1e6,mis=norm(T)*speed+dot(v,T),change=(norm(raw)-x['F'])*1e3,
      du=norm(t0)*1e6,df=norm(raw-tan(F))*1e3,along=dot(unit(u),t0)*1e6,dir=dot(unit(u),unit(t0)),keff=norm(tan(h(t0)))/norm(t0).clamp_min(1e-30)).items():x[name+'_'+key]=val
 ev('N',a);ev('P',b);ev('swapT',an+bt);ev('swapN',bn+at)
 ev('size',an+mul(unit(at),norm(bt)));ev('direction',an+mul(unit(bt),norm(at)))
 for v in [0,0.5,2,4,8,16]:ev('x'+str(v),an+at*v)
 for v in [2,4,8]:ev('full'+str(v),a*v)
 return {k:v.numpy() for k,v in x.items()}
def compute(m):
 states=[]
 for file in sorted(base.glob('*_'+m+'.pt')):
  fr,d=t.load(file,map_location='cpu',weights_only=True);assert not fr
  for j,p in enumerate(d[:-1],1):states.append(calc(p,file,j))
 np.savez(out/(m+'.npz'),**{k:np.concatenate([s[k] for s in states]) for k in states[0]})
def groups(x):
 pre=(x['R0']>1e-6)&(x['slip0']>.01)
 grow=(x['R0']>1e-6)&(x['N_R']>1.05*x['R0'])&(x['P_R']>1.05*x['R0'])&(x['P_speed']>.01)&(x['N_speed']>.01)
 return dict(grow=grow,pre=pre,all=x['j']>0,early=pre&(x['j']<=5),late=pre&(x['j']>=10))
def report(x,group,m):
 z={k:v[m] for k,v in x.items()};med=np.median
 print(group,len(z['j']),'cos',round(med(z['cos']),3),'negative',round((z['cos']<0).mean(),3),'pre speed',round(med(z['slip0']),4))
 for key in ['du','df','change','along','dir','keff']:
  a,b=z['N_'+key],z['P_'+key]
  print(key,*[round(v,5) for v in (med(a),med(b),med(b/np.maximum(a,1e-20)) if key in ('du','df') else med(b-a),(b>a).mean())])
 for k in ['N','P','swapT','swapN','size','direction','x0','x0.5','x2','x4','x8','x16','full2','full4','full8']:
  get=lambda key:z[k+'_'+key]
  print(k,*(round(a,5) for a in (get('gap').sum()/75,get('mis').sum()/75,(get('phi')**2).mean()**.5,get('R').sum()/75,get('ft').sum()/get('R').sum(),get('speed').mean(),get('cap').sum()/75)))
if __name__=='__main__':
 for m in ('native','literal'):
  compute(m);x=dict(np.load(out/(m+'.npz')))
  with open(out/(m+'.txt'),'w') as fh:
   import contextlib
   with contextlib.redirect_stdout(fh):
    for g,mask in groups(x).items():report(x,g,mask)
