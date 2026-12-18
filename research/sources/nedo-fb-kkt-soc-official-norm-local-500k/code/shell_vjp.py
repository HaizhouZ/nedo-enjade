"""Derivative of the native shell force at trial, including geometric stiffness."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from soc import load3, add, mul, cross, dot
from enjade.common.fields import Field

@triton.jit
def sub(a,b):
    return add(a,mul(b,-1.))

@triton.jit
def cross_d(a,b,da,db):
    return add(cross(da,b),cross(a,db))

@triton.jit
def unit_d(v,dv,minimum):
    length=tl.sqrt(tl.maximum(dot(v,v),minimum*minimum))
    unit=mul(v,1./length)
    speed=tl.where(dot(v,v)>minimum*minimum,dot(unit,dv),0.)
    tangent=mul(sub(dv,mul(unit,speed)),1./length)
    return unit,tangent,length,speed

@triton.jit
def field(E,i,offset:tl.constexpr):
    return tl.load(E+17*i+offset).to(tl.float32,bitcast=True)

@triton.jit
def push(out,v,y,ok):
    for axis in tl.static_range(3):
        tl.atomic_add(out+3*v+axis,y[axis],mask=ok)

@triton.jit
def shell(E,X,D,Y,P0,P1,DT,SCALE,begin,end,nfree,B:tl.constexpr,HINGE:tl.constexpr):
    row=begin+tl.program_id(0)*B+tl.arange(0,B)
    i=tl.minimum(row,end-1)
    flag=tl.load(E+17*i+6)
    valid=(row<end)&((flag&1)!=0)
    pidx=tl.load(E+17*i+5).to(tl.int32)
    i0=tl.load(E+17*i).to(tl.int32);i1=tl.load(E+17*i+1).to(tl.int32)
    i2=tl.load(E+17*i+2).to(tl.int32)
    valid=valid&(i0>=0)&(i1>=0)&(i2>=0)
    i0=tl.maximum(i0,0);i1=tl.maximum(i1,0);i2=tl.maximum(i2,0)
    x0=load3(X,3*i0,1);x1=load3(X,3*i1,1);x2=load3(X,3*i2,1)
    v0=load3(D,3*i0,1);v1=load3(D,3*i1,1);v2=load3(D,3*i2,1)
    dt=tl.load(DT)
    if not HINGE:
        p=field(E,i,7);q=field(E,i,8);r=field(E,i,9);s=field(E,i,10)
        mu=field(E,i,11);lam=field(E,i,14);alpha=field(E,i,15)
        weight=field(E,i,16)
        a=add(mul(sub(x1,x0),p),mul(sub(x2,x0),r))
        b=add(mul(sub(x1,x0),q),mul(sub(x2,x0),s))
        da=add(mul(sub(v1,v0),p),mul(sub(v2,v0),r))
        db=add(mul(sub(v1,v0),q),mul(sub(v2,v0),s))
        normal,dnormal,area,darea=unit_d(cross(a,b),cross_d(a,b,da,db),1.e-10)
        stress=lam*(area-alpha)
        # Derivatives of the two columns of first Piola stress.
        fa=add(mul(da,mu),add(mul(cross(b,normal),lam*darea),mul(cross_d(b,normal,db,dnormal),stress)))
        fb=add(mul(db,mu),add(mul(cross(normal,a),lam*darea),mul(cross_d(normal,a,dnormal,da),stress)))
        damp=tl.where((flag&2)!=0,2.*field(E,i,13)/dt,0.)
        aa=dot(a,a)-1.-tl.load(P0+4*pidx)
        ab=dot(a,b)-tl.load(P0+4*pidx+1)
        bb=dot(b,b)-1.-tl.load(P0+4*pidx+2)
        dab=dot(da,b)+dot(a,db)
        fa=add(fa,mul(add(add(mul(da,aa),mul(a,2.*dot(a,da))),add(mul(db,ab),mul(b,dab))),damp))
        fb=add(fb,mul(add(add(mul(da,ab),mul(a,dab)),add(mul(db,bb),mul(b,2.*dot(b,db)))),damp))
        y1=mul(add(mul(fa,p),mul(fb,q)),weight)
        y2=mul(add(mul(fa,r),mul(fb,s)),weight)
        push(Y,i0,mul(add(y1,y2),-1.),valid&(i0<nfree))
        push(Y,i1,y1,valid&(i1<nfree))
        push(Y,i2,y2,valid&(i2<nfree))
    else:
        i3=tl.load(E+17*i+3).to(tl.int32)
        valid=valid&(i3>=0)
        i3=tl.maximum(i3,0)
        x3=load3(X,3*i3,1);v3=load3(D,3*i3,1)
        a=sub(x2,x0);b=sub(x3,x0);c=sub(x3,x1);d=sub(x2,x1)
        da=sub(v2,v0);db=sub(v3,v0);dc=sub(v3,v1);dd=sub(v2,v1)
        axis,daxis,le,dle=unit_d(sub(x3,x2),sub(v3,v2),1.e-20)
        n1,dn1,l1,dl1=unit_d(cross(a,b),cross_d(a,b,da,db),1.e-20)
        n2,dn2,l2,dl2=unit_d(cross(c,d),cross_d(c,d,dc,dd),1.e-20)
        sint=dot(cross(n1,n2),axis);cost=dot(n1,n2)
        ds=dot(cross_d(n1,n2,dn1,dn2),axis)+dot(cross(n1,n2),daxis)
        dcst=dot(dn1,n2)+dot(n1,dn2)
        theta=libdevice.atan2(sint,cost)
        dtheta=(cost*ds-sint*dcst)/tl.maximum(cost*cost+sint*sint,1.e-20)
        ref=field(E,i,8);stiff=field(E,i,11)
        damp=tl.where(((flag&2)!=0)&(tl.load(P1+2*pidx+1).to(tl.uint32,bitcast=True)>0),field(E,i,12)/dt,0.)
        delta=theta-ref-tl.load(P1+2*pidx)
        delta=tl.where(delta>3.14159265,delta-6.28318531,tl.where(delta< -3.14159265,delta+6.28318531,delta))
        moment=field(E,i,7)*(stiff*(theta-ref)+damp*delta)
        dm=field(E,i,7)*(stiff+damp)*dtheta
        for vertex in tl.static_range(4):
            if vertex==0:
                idx=i0;u=-le;du=-dle;w=0.*le;dw=0.*le
            elif vertex==1:
                idx=i1;u=0.*le;du=0.*le;w=-le;dw=-dle
            elif vertex==2:
                idx=i2;u=dot(axis,b);du=dot(daxis,b)+dot(axis,db);w=dot(axis,c);dw=dot(daxis,c)+dot(axis,dc)
            else:
                idx=i3;u=-dot(axis,a);du=-dot(daxis,a)-dot(axis,da);w=-dot(axis,d);dw=-dot(daxis,d)-dot(axis,dd)
            g=add(mul(n1,u/l1),mul(n2,w/l2))
            dg=add(add(mul(dn1,u/l1),mul(n1,(du-u*dl1/l1)/l1)),add(mul(dn2,w/l2),mul(n2,(dw-w*dl2/l2)/l2)))
            push(Y,idx,add(mul(g,dm),mul(dg,moment)),valid&(idx<nfree)&(l1>=1.e-6*tl.load(SCALE)*tl.load(SCALE))&(l2>=1.e-6*tl.load(SCALE)*tl.load(SCALE))&(le>=1.e-6*tl.load(SCALE)))

class ShellDerivative:
    def __init__(self,owner,nfree):
        a=owner.assembly
        plan=a.local.plan
        view=torch.from_dlpack
        self.elements=view(plan.elements)
        self.membranes=plan.tri_count
        self.nfree=nfree
        self.prior0=view(a.local.prior0)
        self.prior1=view(a.local.prior1)
        self.dt=view(owner.integration.scalars)[0,int(view(owner.integration.integers)[0,Field.dt]):][:1]
        self.scale=view(owner.integration.scalars)[0,int(view(owner.integration.integers)[0,Field.length_scale]):][:1]
        # Flags 1 and 2 select stable NH elasticity and its optional metric damping.
        flags=self.elements[:self.membranes,6].to(torch.int32)
        if ((flags&5)==5).any().item():
            raise ValueError("Projected membrane force requires a separate derivative")
        assert self.elements.is_contiguous() and self.elements.shape[1]==17
    def apply(self,x,seed,out):
        total=len(self.elements)
        for first,last,hinge in ((0,self.membranes,False),(self.membranes,total,True)):
            if first<last:
                shell[(triton.cdiv(last-first,64),)](self.elements,x,seed,out,self.prior0,self.prior1,self.dt,self.scale,first,last,self.nfree,64,hinge)
