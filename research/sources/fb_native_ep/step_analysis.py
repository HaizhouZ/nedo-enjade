from tangent_audit import *
def analyze(p):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 a,b=rel(p['dx']),rel(p['alt']);at,bt=tan(a),tan(b);an,bn=a-at,b-bt
 R0=mu*dot(p['st'][:,:3].double(),n).relu();ct=p['ct'].double().mean(1)
 m=(R0>1e-6)&(norm(u)*300>.01)
 if not m.any():return None
 def ratio(x,y):return float(x.norm()/y.norm().clamp_min(1e-30))
 def align(x,y):return float((x*y).sum()/(x.norm()*y.norm()).clamp_min(1.e-30))
 g=ratio(p['alt'][:13005],p['dx'][:13005]);s=ratio(bt[m],at[m])
 ls=float((bt[m]*at[m]).sum()/at[m].square().sum().clamp_min(1e-30))
 x=dict(count=int(m.sum()),global_scale=g,local_scale=ratio(b[m],a[m]),t_scale=s,n_scale=ratio(bn[m],an[m]),rel_t=s/g,global_cos=align(p['alt'][:13005],p['dx'][:13005]),t_cos=align(at[m],bt[m]),n_cos=align(an[m],bn[m]),ls=ls,err_fit=ratio(bt[m]-max(ls,0)*at[m],bt[m]),err_raw=ratio(bt[m]-at[m],bt[m]))
 def ev(k,d):
  z=F-(K@d[:,:,None]).squeeze(-1);L=dot(z,n).relu();R=mu*L;raw=tan(z);T=raw*(R/norm(raw).clamp_min(1.e-30)).clamp_max(1)[:,None];slip=u+tan(d);speed=norm(slip)
  gap=300*(R*speed+dot(T,slip));slack=ct*(R-norm(T)).relu()
  phi=speed+slack-t.hypot(speed,slack)
  c=p['c'].double()
  g=dot(rel(p['X'])+d,n)-p['data'][:,15].double()+(c*.01*L).clamp_max(.0001)
  phiN=(t.hypot(g,c*L)-g-c*L)*1e6
  for tag,mask in [('pre',m),('all',t.ones_like(m))]:
   x[k+tag+'normal']=float(phiN[mask].square().mean().sqrt());x[k+tag+'load']=float(L[mask].sum());x[k+tag+'gap']=float(gap[mask].sum());x[k+tag+'err']=float(phi[mask].square().mean().sqrt()*1e6)
 for k,d in [('N',a),('P',b),('T',an+bt),('A',bn+at),('scaled',g*a),('tls',an+at*max(ls,0)),('tscale',an+s*at),('t2',an+at*2),('t8',an+8*at)]:ev(k,d)
 return x
for method in ('native','literal'):
 rows=[]
 for file in sorted(base.glob('*_'+method+'.pt')):
  _,d=t.load(file,map_location='cpu',weights_only=True)
  for j,p in enumerate(d[:-1],1):
   z=analyze(p)
   if z:rows.append(dict(frame=int(file.stem.split('_')[0]),j=j,**z))
 with open(out/(method+'_step.csv'),'w') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(method,len(rows))
 for subgroup in [rows,[r for r in rows if r['j']>=10]]:
  print('states',len(subgroup))
  def get(k):return np.array([r[k] for r in subgroup])
  print({k:round(np.median(get(k)),3) for k in list(rows[0])[3:14]})
  for k in ['N','P','T','A','scaled','tls','tscale','t2','t8']:
   print(k,*[(float(round(np.median(get(k+s)[get('N'+s)>0]/get('N'+s)[get('N'+s)>0]),3)),int(sum(get(k+s)<get('N'+s)))) for s in ['preerr','pregap','allerr','allgap','prenormal','allnormal','preload','allload']])
