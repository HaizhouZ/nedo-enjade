"""Rank-four FP32 trapezoidal update and readout, one warp per vertex/head."""
import torch
from training.fb.m3_cute import warp
import triton
import triton.language as tl

@triton.jit
def _cell(X,Z,B,C,A,L,R,P,K,V,W,F,O,D,Y,S,DY,DS,DX,DZ,DB,DC,DA,DL,DR,DP,DK,DV,DW,DF,DO,DD,
          BACK:tl.constexpr, READ:tl.constexpr, INPUT:tl.constexpr):
    i=tl.program_id(0)
    h=i%3
    p=tl.arange(0,32)
    r=tl.arange(0,4)
    j=tl.arange(0,4)
    pi=i*32+p
    rp=h*128+r[:,None]*32+p[None,:]
    ij=i*16+r[:,None]*4+j[None,:]
    ip=i*128+p[:,None]*4+j[None,:]
    x=tl.load(X+pi)
    v=tl.load(V+pi)
    w=tl.load(W+rp)
    b=tl.load(B+ij)
    k=tl.load(K+ij)
    a=tl.load(A+i)
    l=tl.load(L+i)
    q=tl.load(R+i)
    prev=tl.load(P+ip)
    xw=(x[None,:]*w).to(tl.bfloat16)
    vw=(v[None,:]*w).to(tl.bfloat16)
    b=b.to(tl.bfloat16).to(tl.float32)
    k=k.to(tl.bfloat16).to(tl.float32)
    ub=tl.sum(xw.to(tl.float32)[:,:,None]*b[:,None,:],0)
    vk=tl.sum(vw.to(tl.float32)[:,:,None]*k[:,None,:],0)
    s=prev*a+ub*l+vk*q
    if not BACK:
        tl.store(S+ip,s)
    if READ:
        z=tl.load(Z+pi)
        c=tl.load(C+ij)
        f=tl.load(F+rp)
        o=tl.load(O+rp)
        d=tl.load(D+h)
        u=z[None,:]*f
        sig=tl.sigmoid(u)
        gate=u*sig
        y=tl.sum(s[None,:,:]*c[:,None,:],2)+d*x[None,:]*w
        if not BACK:
            tl.store(Y+pi,tl.sum(y*gate*o,0))
    if BACK:
        ds=tl.load(DS+ip)
        dx=tl.full((32,),0.,tl.float32)
        dw=tl.full((4,32),0.,tl.float32)
        if READ:
            dy=tl.load(DY+pi)
            gy=dy[None,:]*o*gate
            gu=dy[None,:]*o*y*sig*(1+u*(1-sig))
            ds+=tl.sum(gy[:,:,None]*c[:,None,:],0)
            dx+=tl.sum(gy*w*d,0)
            dw+=gy*d*x[None,:]
            tl.store(DZ+pi,tl.sum(gu*f,0))
            tl.store(DC+ij,tl.sum(gy[:,:,None]*s[None,:,:],1))
            ir=i*128+r[:,None]*32+p[None,:]
            tl.store(DF+ir,gu*z[None,:])
            tl.store(DO+ir,dy[None,:]*y*gate)
            tl.store(DD+i,tl.sum(tl.sum(gy*w*x[None,:],1),0))
        tl.store(DA+i,tl.sum(tl.sum(ds*prev,1),0))
        tl.store(DL+i,tl.sum(tl.sum(ds*ub,1),0))
        tl.store(DR+i,tl.sum(tl.sum(ds*vk,1),0))
        gb=tl.sum(ds[None,:,:]*b[:,None,:],2)*l
        gk=tl.sum(ds[None,:,:]*k[:,None,:],2)*q
        tl.store(DX+pi,dx+tl.sum(gb*w,0))
        # Stack both rank contractions into the same warp GEMM.
        pair=tl.join(xw,vw)
        lhs=tl.reshape(tl.permute(tl.join(pair,pair),(0,2,3,1)),(16,32))
        rhs=tl.reshape(tl.join(tl.join(ds,ds),tl.join(ds,ds)),(32,16))
        product=tl.dot(lhs,rhs.to(tl.bfloat16),out_dtype=tl.float32)
        top,_=tl.split(tl.reshape(product,(16,8,2)))
        top,_=tl.split(tl.reshape(top,(16,4,2)))
        top,_=tl.split(tl.permute(tl.reshape(top,(8,2,4)),(0,2,1)))
        db,dk=tl.split(tl.permute(tl.reshape(top,(4,2,4)),(0,2,1)))
        tl.store(DB+ij,db*l)
        tl.store(DW+i*128+r[:,None]*32+p[None,:],dw+gb*x[None,:]+gk*v[None,:])
        if INPUT:
            tl.store(DP+ip,ds*a)
            tl.store(DK+ij,dk*q)
            tl.store(DV+pi,tl.sum(gk*w,0))

class Cell(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,z,b,c,a,l,q,p,k,v,w,f,o,d,read):
        args=tuple(value.contiguous() for value in (x,z,b,c,a,l,q,p,k,v,w,f,o,d))
        ctx.save_for_backward(*args)
        ctx.read=read
        ctx.set_materialize_grads(False)
        y,s=warp(list(args),read)
        return (y if read else None),s
    @staticmethod
    def backward(ctx,dy,ds):
        args=ctx.saved_tensors
        n=args[0].shape[0]
        read=ctx.read
        if ds is None:ds=torch.zeros_like(args[7])
        if read and dy is None:dy=torch.zeros_like(args[0])
        g=[torch.empty_like(a) if (read or i in (0,2,4,5,6)) else None for i,a in enumerate(args[:10])]
        tmp=[a.new_empty((n,*a.shape)) if read or i==0 else None for i,a in enumerate(args[10:])]
        _cell[(n*3,)](*args,None,None,dy.contiguous() if read else None,ds.contiguous(),*g,*tmp,True,read,read,num_warps=1)
        return (*g,*(a.sum(0) if a is not None else None for a in tmp),None)

def fused(m,x,z,b,c,dt,a,trap,p,k,v,read=True):
    return Cell.apply(x,z,b,c,a,trap*dt,(1-trap)*dt*a,p,k,v,m.mimo_x,m.mimo_z,m.mimo_o,m.D,read)
