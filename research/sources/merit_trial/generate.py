from potential import *
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def cross(a,b):return tuple(a[i]*b[j]-a[j]*b[i] for i,j in ((1,2),(2,0),(0,1)))
def mul(a,s):return tuple(x*s for x in a)
def length(a):return torch.sqrt(safe(dot(a,a)))
def membrane(*v):
    x,y,z=v[:3],v[3:6],v[6:9]
    i,j,k,l,mu,lam,alpha,area,damp=v[18:]
    def col(s,t):return sub(mul(sub(y,x),s),mul(sub(x,z),t))
    a,b=col(i,k),col(j,l)
    r=cross(a,b);J=length(r);n=mul(r,1/J)
    stress=lam*(J-alpha)
    base=.5*(pos(mu+stress)+pos(mu-stress))
    total=0
    for h,(u,w) in enumerate(((-i-k,-j-l),(i,j),(k,l))):
        dp=u*u+w*w
        q=sub(mul(b,u),mul(a,w))
        nc=(base-mu)*dp-pos(stress)/J*dot(q,q)
        ga=cross(q,n)
        for m in range(3):
            d=lam*ga[m]*ga[m]+base*dp-n[m]*n[m]*nc+damp*(dp*(a[m]*a[m]+b[m]*b[m])+(u*a[m]+w*b[m])*(u*a[m]+w*b[m]))
            total=total+v[9+3*h+m]*area*d
    return total.sum(),()
def bending(*v):
    x,y,z,w=v[:3],v[3:6],v[6:9],v[9:12]
    e=sub(w,z);le=length(e);t=mul(e,1/le)
    a,b,c,d=sub(z,x),sub(w,x),sub(w,y),sub(z,y)
    r,s=cross(a,b),cross(c,d)
    p,q=mul(r,1/safe(dot(r,r))),mul(s,1/safe(dot(s,s)))
    g=(*mul(p,-le),*mul(q,-le),*sub(mul(p,dot(t,b)),mul(q,-dot(t,c))),*sub(mul(q,-dot(t,d)),mul(p,dot(t,a))))
    return (v[-1]*sum(h*x*x for h,x in zip(v[12:24],g))).sum(),()
def lower(func,names,indices,name):
    from torch.fx.experimental.proxy_tensor import make_fx
    fn=torch.func.grad(func,argnums=indices,has_aux=True)
    graph=make_fx(fn)(*[torch.ones(3,dtype=torch.float64) for k in names]).graph
    print(set(str(n.target) for n in graph.nodes if n.op=='call_function'))
    lines=['import triton','import triton.language as tl','','@triton.jit','def '+name+'('+','.join(names)+'):']
    op={'add':'+','sub':'-','rsub':'-','mul':'*','div':'/','gt':'>','ge':'>=','lt':'<','le':'<=','bitwise_and':'&','bitwise_or':'|'}
    reg={};it=iter(names)
    for i,node in enumerate(graph.nodes):
        def ref(a):return reg[a] if a in reg else repr(a)
        if node.op=='placeholder':reg[node]=next(it);continue
        if node.op=='output':
            grad,aux=node.args[0]
            lines.append('    return '+','.join(ref(a) for a in (*grad,*aux)));break
        fn=str(node.target).split('.')[1]
        if fn in ('ones_like','expand'):reg[node]='1.0';continue
        if fn in ('zeros_like','zeros'):reg[node]='0.0';continue
        if fn=='sum':continue
        if fn in ('scalar_tensor','detach','alias','clone','_to_copy'):reg[node]=ref(node.args[0]);continue
        a=[ref(z) for z in node.args]
        if fn in op:
            if fn=='rsub':a.reverse()
            expr=' '+op[fn]+' ';expr=expr.join(a)
        elif fn in ('where','sqrt'):expr='tl.'+fn+'('+','.join(a)+')'
        elif fn=='neg':expr='-'+a[0]
        elif fn=='reciprocal':expr='1.0/'+a[0]
        else:raise ValueError(node)
        reg[node]=f'r{i}';lines.append(f'    r{i} = '+expr)
    open('local_generated.py','a').write('\n'.join(lines)+'\n')
open('local_generated.py','w').close()
lower(work,'d x y L u v g0 x0 y0 c cx cy q w mu eta slip0'.split(),(*range(12),16),'local')
for f,n,m in [(membrane,27,9),(bending,25,12)]:lower(f,['a'+str(i) for i in range(n)],tuple(range(m)),f.__name__)
