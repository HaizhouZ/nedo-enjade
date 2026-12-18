from secant import *
@triton.jit
def disk(f,n,r):
    a=dot(f,n)
    ft=add(f,mul(n,-a))
    return add(mul(n,tl.maximum(a,0.)),mul(ft,tl.minimum(1.,r*tl.rsqrt(tl.maximum(dot(ft,ft),1.e-30)))))

@triton.jit
def endpoint_mesh(I,X,DX,Status,Rows,Keys,State,Data,C,CT,Inp,G,POST:tl.constexpr,PROJECT:tl.constexpr,CAP:tl.constexpr,N,INV:tl.constexpr,WIDTH:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    q=tl.load(I+INV).to(tl.float32,bitcast=True)
    width=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        slot=tl.load(Rows+i,i<count,-1)
        ok=(slot>=0)&(slot<CAP)
        s=tl.where(ok,slot,0)
        if POST:
            scatter(G,Inp,s,load3(Inp,20*s+8,1),ok,N)
        else:
            n=load3(State,8*s+4,1)
            c=tl.load(C+s)
            t,b=basis(n)
            y=add(relative(X,Inp,s,N),relative(DX,Inp,s,N))
            slip=add(y,mul(load3(Data,s,CAP),-1.))
            g=dot(n,y)-tl.load(Data+15*CAP+s)
            ct=tl.load(CT+2*s)
            cb=tl.load(CT+2*s+1)
            mu=tl.load(Data+12*CAP+s)
            eta=tl.load(Data+13*CAP+s)
            h=load3(State,8*s,1)
            L=tl.maximum(dot(h,n),0.)
            F=force(n,t,b,g,slip,L,h,c,ct,cb,q,width,mu,eta)
            if PROJECT:
                F=disk(F,n,mu*L)
            scatter(G,Inp,s,mul(F,-tl.load(State+8*s+7)),ok&(c>0),N)

@triton.jit
def endpoint_plane(X,DX,I,S,Table,Active,State,OC,OT,G,POST:tl.constexpr,PROJECT:tl.constexpr,N,PS:tl.constexpr,INV:tl.constexpr,WIDTH:tl.constexpr,TH:tl.constexpr,REF:tl.constexpr,PT:tl.constexpr):
    v=tl.program_id(0)*128+tl.arange(0,128)
    p=tl.program_id(1)
    i=tl.minimum(v,N-1)
    s=p*N+i
    ok=(v<N)&(tl.load(Active+s)!=0)&(tl.load(OC+s)>0)
    if tl.sum(ok.to(tl.int32),0)>0:
        n=load3(Table,22*p,1)
        t,b=basis(n)
        y=load3(X,3*i,1)
        if not POST:
            y=add(y,load3(DX,3*i,1))
        slip=add(y,mul(load3(S,tl.load(I+REF)+3*i,1),-1.))
        g=dot(n,y)-(tl.load(Table+22*p+3)+tl.load(S+tl.load(I+TH)+i))
        q=tl.load(I+INV).to(tl.float32,bitcast=True)
        width=tl.load(I+WIDTH).to(tl.float32,bitcast=True)
        start=tl.load(I+PT)
        size=tl.load(I+start)
        part=tl.load(I+start+1+i)
        mu=tl.load(I+start+N+(part+1)*size,mask=start>0,other=0).to(tl.float32,bitcast=True)
        mu=tl.where(start>0,mu,tl.load(Table+22*p+8))
        eta=tl.load(Table+22*p+9)
        z=load3(State,s*PS,1)

        c=tl.load(OC+s);ct=tl.load(OT+2*s);cb=tl.load(OT+2*s+1)
        L=tl.maximum(dot(n,z),0.)
        F=force(n,t,b,g,slip,L,z,c,ct,cb,q,width,mu,eta)
        if not POST:
            if PROJECT:
                F=disk(F,n,mu*L)
            F=mul(F,-1.)
        for j in tl.static_range(3):
            tl.atomic_add(G+3*i+j,F[j],mask=ok)

def accumulate(op,dx,post,project):
    if not post:op.signal.zero_()
    endpoint_mesh[(32,)](op.i,op.x,dx,*op.inputs,op.signal,post,project,op.cap,op.N,Field.fb_inverse,Field.mesh_width)
    if op.p:
        endpoint_plane[(triton.cdiv(op.N,128),op.p)](op.x,dx,op.i,op.s,*op.plane,op.signal,post,project,op.N,op.plane[2].shape[2],Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)
