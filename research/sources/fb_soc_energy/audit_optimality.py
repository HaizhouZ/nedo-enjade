from pathlib import Path
import numpy as np
import csv
def dot(a,b):
    return np.sum(a*b,axis=1)
def norm(a):
    return np.linalg.norm(a,axis=1)
def relative(p,x):
    ids=p[:,:4].copy().view(np.int32)
    return np.sum(x[ids.clip(min=0)].astype(float)*np.where(ids>=0,p[:,4:8],0.)[:,:,None],axis=1)
def proj(a,b):
    r=norm(b)
    l=np.where(r<=a,a,np.maximum(0,(a+r)/2))
    return l,b*np.minimum(1,l/np.maximum(r,1e-35))[:,None]
def components(f,n,mu):
    l=dot(f,n)
    return l,(f-l[:,None]*n)/mu[:,None]
def geom(y,n,data):
    d=y-data[:,:3]
    return dot(y,n)-data[:,15],d-dot(d,n)[:,None]*n
def kkt(f,n,data,y,rho,w,prev,c):
    mu=data[:,12]
    l,t=components(f,n,mu)
    g,s=geom(y,n,data)
    a=g+mu*norm(s)+np.minimum(w,rho*l)
    b=mu[:,None]*s
    if prev is not None:
        l0,t0=components(prev,n,mu)
        a+=rho*(l-l0)
        b+=rho[:,None]*(t-t0)
    v,z=proj(c*l-a,c[:,None]*t-b)
    return np.hypot(c*l-v,norm(c[:,None]*t-z))
def unit(v):
    return v/norm(v)[:,None]
def check(path):
    with np.load(path) as d:
        idx=d['same']
        old=d['old'][idx]
        f=old[:,17:20].astype(float)
        y=relative(old,d['pretrial'])+relative(old,d['z'])
        pre=d['state'][idx].astype(float)
        n=unit(pre[:,4:7])
        data=d['predata'][idx].astype(float)
        mu=data[:,12]
        w=float(d['width'])
        rho=d['pre_c'][idx].astype(float)*float(d['q'])
        assert (mu>0).all() and (rho>0).all()
        first=kkt(f,n,data,y,rho,w,pre[:,:3],rho)
        c=d['c'][idx].astype(float)
        yp=relative(d['post'][idx],d['trial'])
        npst=unit(d['post_state'][idx,4:7].astype(float))
        post=d['data'][idx].astype(float)
        second=kkt(f,npst,post,yp,c*d['q'],w,None,c*d['q'])
        third=kkt(f,npst,post,yp,c*d['q'],w,pre[:,:3],c*d['q'])
        active=norm(f)>1e-6
        pick=np.flatnonzero(active)[::8]
        K=old[pick,8:17].astype(float).reshape(-1,3,3).transpose(0,2,1)
        n,data,mu,rho,y,pre=[v[pick] for v in (n,data,mu,rho,y,pre)]
        l0,t0=components(pre[:,:3],n,mu)
        def solve(v):
            g,s=geom(v,n,data)
            t=t0-(mu/rho)[:,None]*s
            r=norm(t)
            a=g+mu*norm(s)-rho*l0
            lo=np.zeros_like(a)
            hi=r+abs(a)/rho+1
            for _ in range(48):
                mid=(lo+hi)/2
                deriv=a+rho*mid+np.minimum(rho*mid,w)+rho*np.minimum(mid-r,0)
                lo=np.where(deriv<0,mid,lo)
                hi=np.where(deriv<0,hi,mid)
            L=(lo+hi)/2
            return L[:,None]*n+(mu*np.minimum(1,L/np.maximum(r,1e-30)))[:,None]*t
        direction=unit(np.random.default_rng(317).standard_normal(n.shape))
        h=1e-9
        fd=(solve(y-h*direction)-solve(y+h*direction))/(2*h)
        analytic=(K@direction[:,:,None]).squeeze(2)
        error=norm(fd-analytic)/np.maximum(norm(analytic),1e-8)
        return np.stack([first[active],second[active],third[active]],axis=1),error,len(idx),idx.sum()
all_rows=[]
errs=[]
total=matched=0
with open('segmented/optimality.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('trial active pre_p99_m post_unreg_p99_m post_reg_p99_m fd_count fd_median fd_p99'.split())
    for path in sorted(Path('segmented/dyn_grad').glob('*_[0-9][0-9][0-9]_1?.npz')):
        values,err,size,num=check(path)
        total+=size
        matched+=num
        all_rows.append(values)
        errs.append(err)
        writer.writerow([path.stem,len(values),*np.quantile(values,.99,axis=0),len(err),np.median(err),np.quantile(err,.99)])
a=np.concatenate(all_rows)
e=np.concatenate(errs)
print(total,matched,len(a),len(e))
print(np.quantile(a,[.5,.9,.99,1],axis=0))
print(np.quantile(e,[.5,.9,.99,1]),sum(e<.01))
