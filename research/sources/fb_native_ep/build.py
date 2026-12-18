s=open('secant.py').read()
mesh=s[s.index('@triton.jit\ndef correct'):s.index('@triton.jit\ndef planes')]
mesh=mesh.replace('correct(I,X','endpoint_mesh(I,X,DX').replace('OldKeys,U,G','G,POST:tl.constexpr,PROJECT:tl.constexpr')
mesh=mesh[:mesh.index('        ok=ok&')]+'''        if POST:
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

'''
planes=s[s.index('@triton.jit\ndef planes'):s.index('class Secant')]
planes=planes.replace('planes(X,I','endpoint_plane(X,DX,I').replace('OA,OH,OC,OT,G','OC,OT,G,POST:tl.constexpr,PROJECT:tl.constexpr').replace('&(tl.load(OA+s)!=0)','').replace('        slip=', '        if not POST:\n            y=add(y,load3(DX,3*i,1))\n        slip=').replace('        h=load3(OH,s*PS,1)','')
planes=planes[:planes.index('        old=force')]+'''        L=tl.maximum(dot(n,z),0.)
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
'''
open('endpoint.py','w').write('''from secant import *
@triton.jit
def disk(f,n,r):
    a=dot(f,n)
    ft=add(f,mul(n,-a))
    return add(mul(n,tl.maximum(a,0.)),mul(ft,tl.minimum(1.,r*tl.rsqrt(tl.maximum(dot(ft,ft),1.e-30)))))

'''+mesh+planes)
s=open('fb.py').read().replace('from secant import Secant','from secant import Secant\nfrom endpoint import accumulate\nMODE=sys.argv[1] if __name__=="__main__" else "native"').replace('        self.use_secant=True','        self.use_secant=True\n        for op in self.secants: op.signal=torch.zeros_like(op.x)').replace('            be.advance(self.stage)','''            if train and MODE!="native":
                for op,d in zip(self.secants,full.unbind()):accumulate(op,d,False,MODE=="projected")
            be.advance(self.stage)''').replace('        if train:\n            grads=', '''            if train and MODE!="native":
                for op in self.secants:accumulate(op,op.x,True,False)
                change=torch.stack([op.signal for op in self.secants]).index_select(0,sel).index_select(1,self.idx)
                ok=ok & torch.isfinite(change).flatten(1).all(1)
                g=torch.where(ok[:,None,None],change-post,0.)
        if train:
            grads=''')
open('fb.py','w').write(s)
