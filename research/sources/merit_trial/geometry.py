import triton
import triton.language as tl
from local_generated import membrane,bending

@triton.jit
def shell(X,E,Prior,H,G,start,count,BEND:tl.constexpr):
    row=tl.program_id(0)*128+tl.arange(0,128)
    r=tl.minimum(row,count-1)+start
    e=E+17*r
    flags=tl.load(e+6)
    valid=(row<count)&((flags&1)!=0)&(tl.load(e)>=0)&(tl.load(e+1)>=0)
    args=()
    for j in tl.static_range(4 if BEND else 3):
        idx=tl.maximum(0,tl.load(e+j))
        for k in tl.static_range(3):
            args+=(tl.load(X+3*idx+k),)
    for j in tl.static_range(4 if BEND else 3):
        idx=tl.maximum(0,tl.load(e+j))
        for k in tl.static_range(3):
            args+=(tl.load(H+3*idx+k),)
    if BEND:
        prior=tl.load(e+5)
        on=((flags&2)!=0)&(tl.load(Prior+2*prior+1).to(tl.int32,bitcast=True)!=0)
        stiffness=tl.load(e+7).to(tl.float32,bitcast=True)*(tl.load(e+11).to(tl.float32,bitcast=True)+tl.where(on,300.*tl.load(e+12).to(tl.float32,bitcast=True),0.))
        adj=bending(*args,stiffness)
    else:
        for col in tl.static_range(10):
            if col!=5 and col!=6:
                args+=(tl.load(e+7+col).to(tl.float32,bitcast=True),)
        damp=tl.where((flags&2)!=0,600.*tl.load(e+13).to(tl.float32,bitcast=True),0.)
        adj=membrane(*args,damp)
    for j in tl.static_range(4 if BEND else 3):
        idx=tl.load(e+j)
        for k in tl.static_range(3):
            tl.atomic_add(G+3*idx+k,adj[3*j+k],mask=valid)

@triton.jit
def diag3(Bulk,i):
    a=()
    for k in tl.static_range(3):
        v=tl.load(Bulk+3*i+k)
        a+=(tl.where(v>0.,1./v,0.),)
    return a
@triton.jit
def prod(a,b):
    return a[0]*b[0],a[1]*b[1],a[2]*b[2]
