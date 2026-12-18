import fb
from check import *
from chain import mesh,shell,Field
a=th.load('frame900-'+(sys.argv[1] if len(sys.argv)>1 else '15')+'.pt',map_location='cpu',weights_only=False)
case=Replay(a)
pre,p=a['pre'],a['post']
dx=a['dx'][0].double().requires_grad_()
ref=th.autograd.grad(case.merit(dx),dx)[0]
def gpu(x):return x.cuda().contiguous()
def ints(x):return gpu(th.as_tensor(x,dtype=th.int32))
n=len(case.P)
m=len(p['slots'])
D=gpu(th.cat([a['dx'][0],th.zeros(n-case.n,3)]))
X=gpu(pre['trial'])
S=gpu(a['old'])
I=ints(th.zeros(512))
I.view(th.float32)[Field.fb_inverse]=a['inv']
I.view(th.float32)[Field.mesh_width]=a['width']
G=th.zeros_like(X)
H=th.zeros_like(X)
metric=G.new_zeros(7)
keys=ints(th.arange(m*2))
oldkeys=keys.clone()
oldkeys[:m][~case.same.cuda()]=-1
bulk=gpu(a['bulk'])
mesh[(32,)](X,D,I,ints([0,m]),ints(th.arange(m)),keys,gpu(p['st']),gpu(p['data'].T),gpu(a['c']),gpu(a['ct']),gpu(p['packet']),gpu(case.o),oldkeys,gpu(case.no.float()),G,metric,S,bulk,H,gpu(p["anchor"]),gpu(p["trial"]),gpu(pre["anchor"]),Field.old_q,m,n,Field.fb_inverse,Field.mesh_width)
print('mesh',metric,H.norm(),G.norm())
for start,count,bend in [(0,a['tri'],False),(a['tri'],len(a['elements'])-a['tri'],True)]:
    shell[((count+127)//128,)](gpu(p['trial']),gpu(a['elements'].view(th.int32)),gpu(a['p1']),H,G,start,count,bend)
res=G[:case.n].cpu().double()-p['rhs'][0]
print('norms',res.norm(),ref.norm(),'error',err(res,ref),'cos',float(dot(unit(res.flatten()),unit(ref.flatten()))))
