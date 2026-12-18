import fb,sys
from secant import *
sys.path.insert(0,'../contact3/secant')
from newdual import pre_forces,contact,freeze,base,np,Replay
def cpu_pre(a,idx):
    # Use archived shell material and the pre-trial geometry.
    r=Replay(a);p=a['pre'];bulk=r.shell(r.P)[1]
    f0,f1=pre_forces(a,idx)
    from newdual import unit,dot as dt
    i=p['packet'][:,:4].contiguous().view(torch.int32).long().clamp_min(0)
    w=p['packet'][:,4:8].double();N=p['st'][:,4:7].double()
    u=unit(torch.linalg.cross(N,torch.eye(3,dtype=torch.double)[N.abs().argmin(1)]));v=torch.linalg.cross(N,u)
    d=(torch.where(bulk>0,1/bulk.clamp_min(1e-30),0.)[i]*w.square()[:,:,None]).sum(1)
    return f0,f1,torch.stack([dt(d,z.square()) for z in (N,u,v)],1).float()
def check(k,j):
    a=torch.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
    p,r=a['pre'],a['post'];n=len(p['rhs'][0]);cap=65536
    lookup=torch.full((cap,),-1,dtype=torch.long);lookup[r['slots'].long()]=torch.arange(len(r['slots']))
    idx=lookup[p['slots'].long()]
    m=(idx>=0)&freeze(a)[3][idx]
    f0,f1,c=cpu_pre(a,idx)
    ref=contact(p,n,a['dx'][0].double())[3](f0-f1,m)
    def flat(p):
        ix=p['slots'].long()
        def buf(t,trans=False):
            v=torch.zeros(cap,*t.shape[1:],dtype=t.dtype);v[ix]=t
            return (v.T if trans else v).contiguous().cuda()
        return [torch.tensor([0,len(ix),0],device='cuda',dtype=torch.int32),ix.int().cuda(),buf(p['keys'],True),buf(p['st'])]
    X=p['trial'].cuda();N=len(X);G=torch.zeros_like(X);inp=flat(p)
    old=[torch.zeros(cap,20,device='cuda'),torch.full_like(inp[2],-1),torch.zeros(cap,4,device='cuda')]
    def pad(t):return torch.zeros(cap,*t.shape[1:],dtype=t.dtype).index_copy_(0,p['slots'].long(),t).cuda()
    C=pad(c);I=torch.tensor([a['inv'],a['width']],device='cuda').view(torch.int32)
    snapshot[(32,)](X,*inp,pad(p['data']).T.contiguous(),C[:,0].contiguous(),C[:,1:].contiguous(),pad(p['packet']),*old,cap,N)
    correct[(32,)](I,*flat(r),*old,G,cap,N,0,1)
    err=np.linalg.norm(G[:n].cpu().numpy()-ref)/np.linalg.norm(ref)
    print(k,j,'delta relative error',err,flush=True)
    assert err<.005
for k in (605,900,1195):
    for j in (1,5,15):check(k,j)
