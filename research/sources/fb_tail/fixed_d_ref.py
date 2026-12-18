"""FP64, one correction with fixed contact coordinates of the rotating sphere replay."""
from pathlib import Path
import sys
import torch as th
here=Path(__file__).resolve().parent
sys.path.extend([str(Path.home()/'Documents/nedo-official'),str(here.parent/'fb_chain')])
from nedo.nn.network import LearnedOptimizer, History, node_features, MIN_LOG_SCALE
from potential import work

def dot(a,b): return (a*b).sum(-1)
def norm(x): return x.norm(dim=-1).clamp_min(1.e-24)
def unit(x): return x/norm(x)[...,None]
cross=th.linalg.cross
def rel(x,i,w): return (x[i]*w[...,None]).sum(1)
def ids(p): return p[:,:4].contiguous().view(th.int32).long().clamp_min(0)
def err(x,y): return ((x-y).norm()/y.norm().clamp_min(1e-20)).item()

class Replay:
    def __init__(self,a):
        self.a=a
        pre,p=a['pre'],a['post']
        self.P=pre['trial'].double()
        self.n=n=a['dx'].shape[1]
        self.h=History(*(t.double() for t in a['hist']))
        self.features=node_features(gradient=-pre['rhs'].double(),history=self.h,pinned=th.zeros(n,dtype=th.bool))[0][0]
        self.src,self.dst=th.cat([a['edges'],a['edges'].flip(0)],1).long()
        self.degree=th.bincount(self.dst)[:,None].double()
        e=a['elements'].view(th.int32)
        assert (e[:,6]==1).all()
        self.tr,self.be=[k[(k[:,0]>=0)&(k[:,1]>=0)&(k[:,0]<n)] for k in e.split([a['tri'],len(e)-a['tri']])]
        self.mass=a['mass'].double()*300**2
        self.base=self.shell(self.P)[0]
        lookup={s:j for j,s in enumerate(pre['slots'].tolist())}
        ix=th.tensor([lookup.get(s,-1) for s in p['slots'].tolist()])
        self.same=(ix>=0)&(pre['keys'][ix]==p['keys']).all(1)
        self.o=pre['packet'][ix]
        self.live=(pre['prior_keys']==p['keys']).all(1)
        self.no=pre['prior_st'][:,4:7].double()
        self.saved=pre['prior_st'][:,:3].double()
        self.i=ids(p['packet'])
        self.axis=th.eye(3,dtype=th.double)[p['st'][:,4:7].abs().argmin(1)]
    def neighbor_mean(self,x):
        return th.zeros_like(x).index_add(0,self.dst,x[self.src])/self.degree
    def step(self,net):
        z,d=net.encode(self.features,self)
        s=net.scale_controller(z.mean(0,keepdim=True))
        return d*(self.h.log_scale[0]+s).clamp_min(MIN_LOG_SCALE).exp()
    def shell(self,X):
        n=self.n
        E=.5*(self.mass[:n]*(X[:n]-self.a['inertia'][:n])**2).sum()
        tr=self.tr
        i=tr[:,:3].long()
        f=tr.view(th.float32).double()
        r=f[:,7:11].reshape(-1,2,2)
        m=th.cat([-r.sum(1,keepdim=True),r],1)
        a,b=(m.transpose(1,2)@X[i]).unbind(1)
        mu,lam,alpha,area=f[:,index0].T
        J=norm(cross(a,b))
        N=unit(cross(a,b))
        E=E+.5*(area*(mu*(dot(a,a)+dot(b,b))+lam*(J-alpha)**2)).sum()
        stress=lam*(J-alpha)
        base=.5*((mu+stress).relu()+(mu-stress).relu())
        u,v=m.unbind(2)
        dp=u*u+v*v
        nc=(base-mu)[:,None]*dp-(stress.relu()/J)[:,None]*(u[...,None]*b[:,None]-v[...,None]*a[:,None]).square().sum(2)
        ga=u[...,None]*cross(b,N)[:,None]+v[...,None]*cross(N,a)[:,None]
        diag=area[:,None,None]*(lam[:,None,None]*ga.square()+(base[:,None]*dp)[...,None]-N[:,None].square()*nc[...,None])
        bulk=self.mass.expand(-1,3).index_add(0,i.flatten(),diag.flatten(0,1))
        be=self.be
        i=be[:,:4].long()
        f=be.view(th.float32).double()
        x,y,z,w=X[i].unbind(1)
        e=w-z
        t=unit(e)
        a,b,c,d=z-x,w-x,w-y,z-y
        r,s=cross(a,b),cross(c,d)
        l,h=unit(r),unit(s)
        angle=th.atan2(dot(cross(l,h),t),dot(l,h))
        k=f[:,7]*f[:,11]
        E=E+.5*(k*(angle-f[:,8]).square()).sum()
        p,q=l/norm(r)[:,None],h/norm(s)[:,None]
        g=th.stack([-norm(e)[:,None]*p,-norm(e)[:,None]*q,dot(t,b)[:,None]*p+dot(t,c)[:,None]*q,-dot(t,a)[:,None]*p-dot(t,d)[:,None]*q],1)
        bulk=bulk.index_add(0,i.flatten(),(k[:,None,None]*g.square()).flatten(0,1))
        return E,th.cat([bulk[:n],th.zeros_like(bulk[n:])])
    def merit(self,dx,report=False):
        a=self.a
        post=a['post']
        D=th.cat([dx,th.zeros_like(self.P[self.n:])])
        X=self.P+D
        E,bulk=self.shell(X)
        i=self.i
        w=post['packet'][:,4:8].double()
        N=post['st'][:,4:7].double()
        t=unit(cross(N,self.axis))
        b=cross(N,t)
        inv=th.where(bulk>0,1/bulk.clamp_min(1e-30),0.)
        diag=rel(inv,i,w.square())
        c,cx,cy=[dot(diag,j.square()) for j in (N,t,b)]
        mu,eta,radius=post['data'][:,index1].double().T
        o,no=self.o,self.no
        K=o[:,index2].double().reshape(-1,3,3)
        z=o[:,8:11].double()-(K@rel(D,ids(o),o[:,4:8]).unsqueeze(2)).squeeze(2)
        z=th.where(self.same[:,None],z,self.saved)
        L=th.where(self.live&(dot(no,N)>.5),dot(z,no).relu(),0.)
        def project(f,n):
            v=f-dot(f,n)[:,None]*n
            return v*(mu*L/norm(v)).clamp_max(1.)[:,None]
        T=project(th.where(self.same[:,None],project(z,no),z-L[:,None]*no),N)
        delta=rel(D,i,w)
        slip=rel(self.P-a['old'],i,w)
        gap=dot(N,rel(self.P,i,w))-radius
        _,(val,fn,fu,fv,kn,ku,kv)=work(dot(N,delta),dot(t,delta),dot(b,delta),L,dot(T,t),dot(T,b),gap,dot(t,slip),dot(b,slip),c,cx,cy,a['inv'].double(),a['width'].double(),mu,eta,dot(N,slip))
        episode=post['st'][:,7]
        contact=(val*episode).sum()
        if report:
            F=(fn[:,None]*N+fu[:,None]*t+fv[:,None]*b)*episode[:,None]
            print('relative L2',dict(dx=err(dx,a['dx'][0]),bulk=err(bulk,a['bulk']),weights=err(w,post['packet'][:,4:8]),normal=err(N,post['st'][:,4:7]),dual=err(L[:,None]*N+T,post['st'][:,:3]),c=err(c,a['c']),ct=err(th.stack([cx,cy],1),a['ct']),F=err(F,post['packet'][:,8:11])))
            print('shell,contact,tangential',float(E-self.base),float(contact),float((episode*(-fu*dot(t,delta)-fv*dot(b,delta)-.5*(ku*dot(t,delta)**2+kv*dot(b,delta)**2))).sum()))
        return E-self.base+contact


index0=th.tensor([11,14,15,16],device="cuda")

index1=th.tensor([12,13,15],device="cuda")

index2=th.tensor([11,12,13,12,14,15,13,15,16],device="cuda")
