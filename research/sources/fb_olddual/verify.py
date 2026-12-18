import fb,sys
from secant import *
sys.path.insert(0,'../contact3/secant')
from measure import contact,freeze,base,np
torch.set_num_threads(1)
def check(k,j):
    a=torch.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
    p,r=a['pre'],a['post'];n=len(p['rhs'][0]);cap=65536
    actual,frozen,_,m=freeze(a)
    ref=contact(r,n,a['dx'][0].double())[3](frozen-actual,m)
    def flat(p):
        ix=p['slots'].long()
        def buf(t,trans=False):
            v=torch.zeros(cap,*t.shape[1:],dtype=t.dtype);v[ix]=t
            return (v.T if trans else v).contiguous().cuda()
        return [torch.tensor([0,len(ix),0],device='cuda',dtype=torch.int32),ix.int().cuda(),buf(p['keys'],True),buf(p['st'])]
    X=r['trial'].cuda();N=len(X);G=torch.zeros_like(X);inp=flat(p)
    old=[torch.full_like(inp[2],-1),torch.zeros(cap,6,device='cuda')]
    def pad(t):return torch.zeros(cap,*t.shape[1:],dtype=t.dtype).index_copy_(0,r['slots'].long(),t).cuda()
    I=torch.tensor([a['inv'],a['width']],device='cuda').view(torch.int32)
    snapshot[(32,)](*inp,*old,cap)
    correct[(32,)](I,X,*flat(r),pad(r['data']).T.contiguous(),pad(a['c']),pad(a['ct']),pad(r['packet']),*old,G,cap,N,0,1)
    err=np.linalg.norm(G[:n].cpu().numpy()-ref)/np.linalg.norm(ref)
    print(k,j,'delta relative error',err,flush=True)
    assert err<.005
for k in (605,900,1195):
    for j in (1,5,15):check(k,j)
