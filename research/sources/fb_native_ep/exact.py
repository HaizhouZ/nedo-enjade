from endpoint import *
import cutlass
from cutlass import cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from enjade.solver.soft_linesearch import endpoint_work,projected_force,project_recovered_force,local_arrays,dot as cdot

@cute.kernel
def evaluate(C:cute.Tensor, O:cute.Tensor, Count:cute.Tensor, limit:cutlass.Int32, audit:cutlass.Constexpr):
    start=cute.arch.block_idx()[0]*128+cute.arch.thread_idx()[0]
    for i in range(start,min(Count[1],limit),128*64):
        c=cute.make_rmem_tensor(cute.make_layout((25,)),cutlass.Float32)
        for j in cutlass.range_constexpr(25):
            c[j]=C[25*i+j]
        n,h,s,f=local_arrays(4)
        for j in cutlass.range_constexpr(3):
            n[j],h[j],s[j]=c[11+j],c[14+j],c[17+j]+c[20+j]
            f[j]=0.0
        ct=cute.make_rmem_tensor(cute.make_layout((2,)),cutlass.Float32)
        ct[0],ct[1]=c[23],c[24]
        if c[10]>0:
            projected_force(n,s,h,c[0]-c[1],c[5],f,c[9],c[10],ct,None,c[2])
            load=project_recovered_force(n,c[5],f,max(cdot(n,h),0.0))
            ns=c[3]+c[1]
            if load>0 and ns<0:
                for j in cutlass.range_constexpr(3):
                    f[j]-=n[j]*c[4]*ns
        for j in cutlass.range_constexpr(3):
            O[4*i+j]=-c[8]*f[j]
        if cutlass.const_expr(audit):
            O[4*i+3]=endpoint_work(c,cutlass.Float32(1))
@cute.jit
def launch(C:cute.Tensor,O:cute.Tensor,Count:cute.Tensor,limit:cutlass.Int32,audit:cutlass.Constexpr,stream:cuda.CUstream):
    evaluate(C,O,Count,limit,audit).launch(grid=[64,1,1],block=[128,1,1],stream=stream)

cache={}
def call(C,O,count,audit):
    args=[from_dlpack(a.view(-1),assumed_align=4).mark_layout_dynamic(leading_dim=0) for a in (C,O,count)]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if audit not in cache:cache[audit]=cute.compile(launch,*args,len(C),audit,stream)
    cache[audit](*args,len(C),stream)

@triton.jit
def pack(X,D,Status,Rows,State,Data,C,CT,Inp,A,W,CAP:tl.constexpr,N):
    count=tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        n=load3(State,8*s+4,1)
        h=load3(State,8*s,1)
        x=relative(X,Inp,s,N)
        d=relative(D,Inp,s,N)
        slip=add(x,mul(load3(Data,s,CAP),-1.))
        depth=tl.load(Data+15*CAP+s)
        for j in tl.static_range(3):
            depth-=n[j]*x[j]
        dn=dot(n,d)
        live=ok&~((depth<=0)&(depth<=dn)&(dot(n,h)<=0))
        a=A+i*25
        vals=(depth,dn,tl.load(W),dot(n,slip),tl.load(Data+13*CAP+s),tl.load(Data+12*CAP+s),0.,0.,tl.load(State+8*s+7),-2.,tl.where(live,tl.load(C+s),0.))
        for j in tl.static_range(11):tl.store(a+j,vals[j],i<count)
        for j in tl.static_range(3):
            tl.store(a+11+j,n[j],i<count)
            tl.store(a+14+j,h[j],i<count)
            tl.store(a+17+j,slip[j],i<count)
            tl.store(a+20+j,d[j],i<count)
        tl.store(a+23,tl.load(CT+2*s),i<count)
        tl.store(a+24,tl.load(CT+2*s+1),i<count)
@triton.jit
def distribute(Status,Rows,Inp,O,G,CAP:tl.constexpr,N):
    count=tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        scatter(G,Inp,tl.where(ok,slot,0),load3(O,4*tl.where(ok,i,0),1),ok,N)

def mesh(op,dx,audit=False):
    st,rows,_,state,data,c,ct,inp=op.inputs
    if not hasattr(op,'buf'):
        op.buf=(op.x.new_empty((op.cap,25)),op.x.new_empty((op.cap,4)))
    A,O=op.buf
    pack[(32,)](op.x,dx,st,rows,state,data,c,ct,inp,A,op.i.view(torch.float32).flatten()[Field.mesh_width:],op.cap,op.N)
    call(A,O,st,audit)
    distribute[(32,)](st,rows,inp,O,op.signal,op.cap,op.N)

@triton.jit
def pack_planes(X,D,I,S,Table,Active,H,C,T,A,N,PS:tl.constexpr,WIDTH:tl.constexpr,TH:tl.constexpr,REF:tl.constexpr):
    v=tl.program_id(0)*128+tl.arange(0,128)
    p=tl.program_id(1)
    i=tl.minimum(v,N-1)
    s=p*N+i
    a=A+25*s
    n=load3(Table,22*p,1)
    h=load3(H,PS*s,1)
    x=load3(X,3*i,1)
    d=load3(D,3*i,1)
    slip=add(x,mul(load3(S,tl.load(I+REF)+3*i,1),-1.))
    depth=tl.load(Table+22*p+3)+tl.load(S+tl.load(I+TH)+i)
    for j in tl.static_range(3):depth-=n[j]*x[j]
    dn=dot(n,d)
    live=(tl.load(Active+s)!=0)&~((depth<=0)&(depth<=dn)&(dot(n,h)<=0))
    vals=(depth,dn,tl.load(I+WIDTH).to(tl.float32,bitcast=True),dot(n,slip),tl.load(Table+22*p+9),tl.load(Table+22*p+8),0.,0.,1.,-2.,tl.where(live,tl.load(C+s),0.))
    for j in tl.static_range(11):tl.store(a+j,vals[j],v<N)
    for j in tl.static_range(3):
        tl.store(a+11+j,n[j],v<N)
        tl.store(a+14+j,h[j],v<N)
        tl.store(a+17+j,slip[j],v<N)
        tl.store(a+20+j,d[j],v<N)
    tl.store(a+23,tl.load(T+2*s),v<N)
    tl.store(a+24,tl.load(T+2*s+1),v<N)

def accumulate(op,dx,post,project):
    if post:
        # Cancel the actual post-assembly force, including the sample's pair table.
        import endpoint
        return endpoint.accumulate(op,dx,True,False)
    op.signal.zero_()
    mesh(op,dx)
    if op.p:
        if not hasattr(op,'plane_buf'):
            size=op.p*op.N
            op.plane_buf=(op.x.new_empty((size,25)),op.x.new_empty((size,4)),torch.tensor([0,size],device=op.x.device,dtype=torch.int32))
        A,O,count=op.plane_buf
        pack_planes[(triton.cdiv(op.N,128),op.p)](op.x,dx,op.i,op.s,*op.plane,A,op.N,op.plane[2].shape[2],Field.plane_width,Field.collision_thickness,Field.old_q)
        call(A,O,count,False)
        op.signal.add_(O.view(op.p,op.N,4)[:,:,:3].sum(0))
