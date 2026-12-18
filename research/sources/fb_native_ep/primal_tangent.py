"""Experimental 300 Hz mesh-only FB normal plus NeDO smooth Coulomb friction."""
from secant import torch,triton,tl,load3,dot,mul,add
from enjade.common import runtime as gpu

@triton.jit
def update(X,Status,Rows,State,Data,Packet,CAP:tl.constexpr,N,RECOVER:tl.constexpr):
    count=tl.minimum(tl.load(Status+1),CAP)
    for base in range(tl.program_id(0)*128,count,tl.num_programs(0)*128):
        i=base+tl.arange(0,128)
        idx=tl.load(Rows+i,i<count,-1)
        ok=(idx>=0)&(idx<CAP)
        s=tl.where(ok,idx,0)
        ns=load3(State,8*s+4,1)
        n=(ns[0].to(tl.float64),ns[1].to(tl.float64),ns[2].to(tl.float64))
        n=mul(n,1./tl.sqrt(tl.maximum(dot(n,n),1.e-30)))
        zero=tl.full(i.shape,0.,tl.float64)
        x=(zero,zero,zero)
        for j in tl.static_range(4):
            v=tl.load(Packet+20*s+j).to(tl.int32,bitcast=True)
            valid=(v>=0)&(v<N)
            w=tl.where(valid,tl.load(Packet+20*s+4+j),0.).to(tl.float64)
            x=add(x,mul(load3(X,3*tl.where(valid,v,0),1),w))
        slip=add(x,mul(load3(Data,s,CAP),-1.))
        tangent=add(slip,mul(n,-dot(slip,n)))
        dist=tl.sqrt(dot(tangent,tangent))
        ratio=tl.minimum(1.,dist*30000.)
        if RECOVER:
            old=load3(Packet,20*s+17,1)
        else:
            old=load3(State,8*s,1)
        L=tl.maximum(dot(old,n),0.)
        R=L*tl.load(Data+12*CAP+s)
        ft=mul(tangent,-R*ratio*(2.-ratio)/tl.maximum(dist,1.e-30))
        lam=add(mul(n,L),ft)
        if RECOVER:
            for j in tl.static_range(3):
                tl.store(Packet+20*s+17+j,lam[j],ok)
        else:
            # Preserve the assembled normal response (including episode/damping).
            # Tangential force uses the physical current normal multiplier.
            fn=dot(load3(Packet,20*s+8,1),n)
            force=add(mul(n,fn),ft)
            for j in tl.static_range(3):
                tl.store(State+8*s+j,lam[j],ok)
                tl.store(Packet+20*s+8+j,force[j],ok)
            # Remove tangent stiffness from the linear recovery packet.
            xx,xy,xz=load3(Packet,20*s+11,1)
            yy,yz,zz=load3(Packet,20*s+14,1)
            kn=dot(n,(dot(n,(xx,xy,xz)),dot(n,(xy,yy,yz)),dot(n,(xz,yz,zz))))
            vals=(n[0]*n[0],n[0]*n[1],n[0]*n[2],n[1]*n[1],n[1]*n[2],n[2]*n[2])
            for j in tl.static_range(6):
                tl.store(Packet+20*s+11+j,kn*vals[j],ok)

def install(state):
    o,=state.owners
    be=state.backend
    op,=state.secants
    assert not op.p and not o.contact.area_enabled
    st,rows,_,hist,data,_,_,pkt=op.inputs
    original=be.force[o]
    def change(recover):
        with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
            update[(32,)](op.x,st,rows,hist,data,pkt,op.cap,op.N,recover)
    def before_dual():change(True)
    def before_rhs():
        change(False)
        original()
    o.dual_calls=(before_dual,*o.dual_calls)
    be.force[o]=before_rhs
    return before_rhs
