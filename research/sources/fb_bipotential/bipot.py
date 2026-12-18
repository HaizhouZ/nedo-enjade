"""Apply the native shell factors and contact stencils without forming BSR."""
from collections import OrderedDict
import torch,cutlass
from cutlass import cute,Int32,Float32
from cuda.bindings import driver
from enjade.common import runtime as gpu
from enjade.common.math import sym_index
from enjade.assembly.bsr.runtime import plane_diagonal,factor_add

@cute.kernel
def _pairs(pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,nt:Int32,d:cute.Tensor,y:cute.Tensor,on:cute.Tensor):
    k=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if k<cute.size(pairs,mode=[0]) and on[0]!=0:
        a,b=pairs[k,0],pairs[k,1]
        h=cute.make_rmem_tensor(cute.make_ordered_layout((3,3),order=(1,0)),Float32)
        h.fill(0.)
        for at in range(offset[k],offset[k+1]):
            c=src[at]
            factor_add(factors,c//16,c%16//4,c%4,h,nt,False)
        for i in cutlass.range_constexpr(3):
            u,w=Float32(0),Float32(0)
            for j in cutlass.range_constexpr(3):
                u+=h[i,j]*d[b,j,0]
                w+=h[j,i]*d[a,j,0]
            cute.arch.atomic_add(y.iterator+(3*a+i),u)
            if a!=b:
                cute.arch.atomic_add(y.iterator+(3*b+i),w)

from enjade.common.fields import Field
from enjade.common.views import local_arrays
from enjade.common.math import dot
from enjade.contact.response import projected_force,plane_mu,plane_width,plane_predictor,plane_boundary,fb_inverse

@cute.jit
def gap(n,slip,g,mu,rho,width,F,H,d,z,out,metrics,rev:cutlass.Constexpr):
    # z = J W r. The pre-outer stencil and Jacobian stay fixed.
    raw,t,s,e,adj=local_arrays(5)
    for i in cutlass.range_constexpr(3):
        raw[i]=F[i]
        for j in cutlass.range_constexpr(3):
            raw[i]-=H[i,j]*d[j]
    a=dot(raw,n)
    L=max(a,0.)
    R=mu*L
    for i in cutlass.range_constexpr(3):
        t[i]=raw[i]-a*n[i]
        s[i]=slip[i]+d[i]
    sn=dot(s,n)
    for i in cutlass.range_constexpr(3):
        s[i]-=sn*n[i]
    length=cute.math.sqrt(dot(t,t))
    speed=cute.math.sqrt(dot(s,s))
    scale=min(1.,R/max(length,1.e-30))
    if cutlass.const_expr(not rev):
        for i in cutlass.range_constexpr(3):
            out[i]=F[i]-L*n[i]-scale*t[i]
    else:
        # Fenchel gap of integral_0^L min(rho*l,width) dl on L>=0.
        # Continue outside the hard domain with a squared infeasibility penalty.
        rho=max(rho,1.e-20)
        x=g+dot(n,d)
        u=max(x,-width)
        m=min(rho*L,width)
        h=max(-u,0.)
        gn=(u+h)*L+0.5*(m-h)*(m-h)/rho+(width-h)*max(L-width/rho,0.)
        gn+=0.5*(x-u)*(x-u)/rho
        gt=R*speed+scale*dot(t,s)
        cute.arch.atomic_add(metrics.iterator+2*cute.arch.thread_idx()[0],gn)
        cute.arch.atomic_add(metrics.iterator+2*cute.arch.thread_idx()[0]+1,gt)
        gx=L-h/rho if x>=-width else (x-u)/rho
        gl=u+m+mu*speed-dot(z,n)
        for i in cutlass.range_constexpr(3):
            e[i]=s[i]-z[i]+dot(n,z)*n[i]
        radial=dot(t,e)/max(length,1.e-30)
        if length>R:
            gl+=mu*radial
        for i in cutlass.range_constexpr(3):
            adj[i]=e[i]
            if length>R:
                adj[i]=scale*(e[i]-radial*t[i]/max(length,1.e-30))
            if a>0:
                adj[i]+=gl*n[i]
            else:
                adj[i]=0.
        for i in cutlass.range_constexpr(3):
            out[i]=gx*n[i]+scale*t[i]+R*s[i]/max(speed,1.e-30)
            for j in cutlass.range_constexpr(3):
                out[i]-=H[j,i]*adj[j]

@cute.kernel
def _vertices(I:cute.Tensor,S:cute.Tensor,X:cute.Tensor,tab:cute.Tensor,active:cute.Tensor,state:cute.Tensor,tan:cute.Tensor,comp:cute.Tensor,D:cute.Tensor,Z:cute.Tensor,Y:cute.Tensor,on:cute.Tensor,M:cute.Tensor,dt:Float32,rev:cutlass.Constexpr):
    v=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if v<cute.size(Y,mode=[0]):
        d,z,n,F,slip,lam,out=local_arrays(7)
        mass=S[0,I[0,Field.particle_mass]+v]/(dt*dt)
        for i in cutlass.range_constexpr(3):
            d[i]=D[v,i,0]
            z[i]=Z[v,i,0]
            Y[v,i]=mass*z[i]
        if on[0]!=0:
            for p in range(cute.size(tab,mode=[1])):
                if active[p,v,0]!=0:
                    H=cute.make_rmem_tensor((3,3),Float32)
                    C=cute.make_rmem_tensor((2,),Float32)
                    for i in cutlass.range_constexpr(3):
                        n[i]=tab[0,p,i]
                        lam[i]=state[p,v,i,0]
                        slip[i]=X[0,v,i]-S[0,I[0,Field.old_q]+3*v+i]
                    for i in cutlass.range_constexpr(2):
                        C[i]=tan[p,v,i,0]
                    mu=plane_mu(I,0,v,tab[0,p,8])
                    w=plane_width(I,0,v)
                    g=Float32(0.)
                    for i in cutlass.range_constexpr(3):
                        g+=n[i]*X[0,v,i]
                    g-=plane_boundary(tab,0,p,v,cute.size(Y,mode=[0]))+S[0,I[0,Field.collision_thickness]+v]
                    fn,ns=projected_force(n,slip,lam,-g,mu,F,I[0,Field.contact_normal_form],comp[p,v,0],C,H,w,plane_predictor(state,p,v,0),fb_inverse(I,0))
                    if fn>0 and ns<0:
                        for i in cutlass.range_constexpr(3):
                            F[i]-=tab[0,p,9]*ns*n[i]
                            for j in cutlass.range_constexpr(3):
                                H[i,j]+=tab[0,p,9]*n[i]*n[j]
                    gap(n,slip,g,mu,comp[p,v,0]*fb_inverse(I,0),w,F,H,d,z,out,M,rev)
                    for i in cutlass.range_constexpr(3):
                        Y[v,i]+=out[i]

@cute.kernel
def _mesh(I:cute.Tensor,X:cute.Tensor,status:cute.Tensor,rows:cute.Tensor,state:cute.Tensor,data:cute.Tensor,comp:cute.Tensor,P:cute.Tensor,D:cute.Tensor,Z:cute.Tensor,Y:cute.Tensor,on:cute.Tensor,M:cute.Tensor,rev:cutlass.Constexpr):
    k=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    if k<status[0,1] and k<cute.size(rows,mode=[1]) and on[0]!=0:
        r=rows[0,k]
        if r>=0 and r<cute.size(P,mode=[1]):
            d,z,n,F,slip,x,out=local_arrays(7)
            H=cute.make_rmem_tensor((3,3),Float32)
            d.fill(0.)
            z.fill(0.)
            x.fill(0.)
            for c in cutlass.range_constexpr(4):
                v=P[0,r,c].bitcast(Int32)
                if v>=0 and v<cute.size(Y,mode=[0]):
                    for j in cutlass.range_constexpr(3):
                        d[j]+=P[0,r,4+c]*D[v,j,0]
                        z[j]+=P[0,r,4+c]*Z[v,j,0]
                        x[j]+=P[0,r,4+c]*X[0,v,j]
            for i in cutlass.range_constexpr(3):
                n[i]=state[0,r,4+i]
                F[i]=P[0,r,8+i]
                slip[i]=x[i]-data[0,i,r]
                for j in cutlass.range_constexpr(3):
                    H[i,j]=P[0,r,11+sym_index(i,j,3)]
            width=I[0,Field.mesh_width].bitcast(Float32)
            gap(n,slip,dot(x,n)-data[0,15,r],data[0,12,r],comp[0,r]*fb_inverse(I,0),width,F,H,d,z,out,M,rev)
            for c in cutlass.range_constexpr(4):
                v=P[0,r,c].bitcast(Int32)
                if v>=0 and v<cute.size(Y,mode=[0]):
                    for j in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(Y.iterator+(3*v+j),P[0,r,4+c]*out[j])

@cute.jit
def launch(I:cute.Tensor,S:cute.Tensor,X:cute.Tensor,tab:cute.Tensor,active:cute.Tensor,state:cute.Tensor,tan:cute.Tensor,comp:cute.Tensor,pairs:cute.Tensor,offset:cute.Tensor,src:cute.Tensor,factors:cute.Tensor,status:cute.Tensor,rows:cute.Tensor,hist:cute.Tensor,data:cute.Tensor,c:cute.Tensor,P:cute.Tensor,D:cute.Tensor,Z:cute.Tensor,Y:cute.Tensor,on:cute.Tensor,M:cute.Tensor,dt:Float32,nt:Int32,rev:cutlass.Constexpr,stream:driver.CUstream):
    _vertices(I,S,X,tab,active,state,tan,comp,D,Z,Y,on,M,dt,rev).launch(grid=[cute.ceil_div(cute.size(Y,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
    _pairs(pairs,offset,src,factors,nt,Z,Y,on).launch(grid=[cute.ceil_div(cute.size(pairs,mode=[0]),128),1,1],block=[128,1,1],stream=stream)
    _mesh(I,X,status,rows,hist,data,c,P,D,Z,Y,on,M,rev).launch(grid=[cute.ceil_div(cute.size(rows,mode=[1]),128),1,1],block=[128,1,1],stream=stream)

_cache=OrderedDict()
class Operator:
    def __init__(self,be,owners):
        self.calls={}
        self.y=[];self.z=[];self.metrics=[];self.w=[]
        for o in owners:
            a=o.assembly;p=o.plane.data;m=a.material;w=o.integration;h=o.contact.history
            I=torch.from_dlpack(w.integers)[0]
            assert not int(I[Field.freeze_friction_recovery]) and not int(I[Field.body_soft_contact_width])
            N=w.positions.shape[1]
            y=gpu.empty((N,3),device=w.positions.device)
            z=gpu.empty((N,3,1),device=w.positions.device)
            metric=gpu.zeros((256,),device=w.positions.device)
            self.y.append(torch.from_dlpack(y));self.z.append(torch.from_dlpack(z).view(N,3));self.metrics.append(torch.from_dlpack(metric))
            for rev in [False,True]:
                ts=[(w.integers,1),(w.scalars,1),(w.trial,2),(p.table,2),(p.active,2),(p.state,3),(p.tangent_compliance,3),(p.compliance,2),(m.pairs,1),(m.contributions,0),(m.sources,0),(a.data.factors,1),(w.status,1),(h.rows,1),(h.state,2),(h.data,2),(o.contact.compliance,1),(a.contact_inputs,2),(a.data.displacement,2),(z if rev else a.data.displacement,2),(y,1),(be.flags[o][0][0],0),(metric,0)]
                key=(rev,tuple((tuple(t.shape),tuple(t.strides),str(t.dtype)) for t,_ in ts))
                args=tuple(t.as_cute(i) for t,i in ts)+(Float32(a.initial_dt),Int32(a.local.plan.tri_count),rev)
                if key not in _cache:
                    _cache[key]=cute.compile(launch,*args,driver.CUstream(0))
                    if len(_cache)>32:_cache.popitem(last=False)
                self.calls[o,rev]=(_cache[key],args)
        self.w=be.energy_diagonals
    def apply(self,o,rev):
        fn,args=self.calls[o,rev]
        fn(*args[:-1],driver.CUstream(gpu.current_stream().cuda_stream))
    def score(self,world,pre):
        sel=world.sel;idx=world.idx
        world.stage(lambda o:self.apply(o,False))
        r=torch.stack(self.y).index_select(0,sel).index_select(1,idx)-pre
        z=r/torch.stack(self.w).index_select(0,sel).index_select(1,idx).clamp_min(1.e-10)
        full=torch.zeros((len(self.z),len(self.z[0]),3),device=z.device)
        full[sel[:,None],idx[None,:]]=z
        torch._foreach_copy_(self.z,list(full.unbind()))
        torch._foreach_zero_(self.metrics)
        world.stage(lambda o:self.apply(o,True))
        vjp=torch.stack(self.y).index_select(0,sel).index_select(1,idx)
        normal,tangent=torch.stack(self.metrics).index_select(0,sel).view(len(sel),128,2).sum(1).unbind(1)
        balance=.5*(r*z).sum((1,2))
        return balance+normal+tangent,vjp,balance,normal,tangent,r
