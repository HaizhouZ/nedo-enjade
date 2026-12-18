"""FP64, one correction on the free DAT branch of the rotating sphere replay."""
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
        old=pre['anchor'].double()
        trial=p['trial'].double()
        self.scale=th.where(trial==old,1.,((p['anchor']-old)/(trial-old)).clamp(0,1))
        self.anchor=old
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
        w=p['packet'][:,4:8]
        # Fixed simplex faces, recompute the continuous closest coordinates.
        eye=th.eye(4,dtype=th.double)
        pos,neg=w.argmax(1),w.argmin(1)
        self.w0=eye[pos]-eye[neg]
        self.B=th.zeros(len(w),2,4,dtype=th.double)
        row,col=th.where((w!=0)&(self.w0==0))
        j=((w!=0)&(self.w0==0)).long().cumsum(1)[row,col]-1
        self.B[row,j]=eye[col]-eye[th.where(w[row,col]>0,pos[row],neg[row])]
        self.pad=th.diag_embed((self.B.abs().sum(2)==0).double())
        self.axis=eye[:3,:3][p['st'][:,4:7].abs().argmin(1)]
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
        mu,lam,alpha,area=f[:,[11,14,15,16]].T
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
        Q=self.anchor+self.scale*(X-self.anchor)
        U=self.B@Q[i]
        coeff=th.linalg.solve(U@U.transpose(1,2)+self.pad,-U@rel(Q,i,self.w0).unsqueeze(2))
        w=self.w0+(coeff*self.B).sum(1)
        N=unit(rel(Q,i,w))
        t=unit(cross(N,self.axis))
        b=cross(N,t)
        inv=th.where(bulk>0,1/bulk.clamp_min(1e-30),0.)
        diag=rel(inv,i,w.square())
        c,cx,cy=[dot(diag,j.square()) for j in (N,t,b)]
        mu,eta,radius=post['data'][:,[12,13,15]].double().T
        o,no=self.o,self.no
        K=o[:,[11,12,13,12,14,15,13,15,16]].double().reshape(-1,3,3)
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

def check(r):
    a=th.load(here/f'frame900-{r}.pt',map_location='cpu',weights_only=False)
    model=LearnedOptimizer().double()
    model.load_state_dict(th.load(here.parent/'official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    case=Replay(a)
    print('round',r)
    with th.no_grad():
        case.merit(a['dx'][0].double(),True)
        print("network dx relative L2",err(case.step(model),a['dx'][0]))
    raw,_=model(gradient=-a['pre']['rhs'].double(),history=case.h,pinned=th.zeros(case.n,dtype=th.bool),graph=case)
    old=th.autograd.grad(raw,tuple(model.parameters()),-a['post']['rhs'].double())
    old=th.cat([g.flatten() for g in old])
    direct=th.autograd.grad(case.step(model),tuple(model.parameters()),-a["post"]["rhs"][0].double())
    direct=th.cat([g.flatten() for g in direct])
    loss=case.merit(case.step(model))
    loss.backward()
    full=th.cat([v.grad.flatten() for v in model.parameters()])
    print("cosine vs unnormalized RHS gradient",float(dot(unit(full),unit(direct))))
    print("cosine vs FB500 update gradient",float(dot(unit(full),unit(old))))
    with th.no_grad():
        for group in ['shared','direction_head','scale_head']:
            pars=[v for k,v in model.named_parameters() if (k.split('.')[0] if '_head.' in k else 'shared')==group]
            size=th.cat([v.grad.flatten() for v in pars]).norm()
            orig=[v.clone() for v in pars]
            def evaluate(e):
                for v,o in zip(pars,orig): v.copy_(o+e*v.grad/size)
                return case.merit(case.step(model))
            errors=[]
            for eps in [1e-6,1e-7,1e-8]:
                fd=(evaluate(eps)-evaluate(-eps))/(2*eps)
                errors.append(float(abs(fd/size-1)))
            for v,o in zip(pars,orig): v.copy_(o)
            print(group,'grad',size.item(),'FD relative errors',errors)
if __name__=='__main__':
    for r in sys.argv[1:] or [15]: check(int(r))
