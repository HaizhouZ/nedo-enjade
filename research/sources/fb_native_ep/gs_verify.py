from sphere_run import torch,gpu
from fb_tangent_sweep import bind
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
    N=4
    def zeros(*s):return torch.zeros(*s,device='cuda')
    X=zeros(N,3);X[1:3,0]=.001
    status=torch.tensor([0,N],device='cuda',dtype=torch.int32)
    rows=torch.arange(N,device='cuda',dtype=torch.int32)
    hist=zeros(N,8); hist[:,6]=1
    data=zeros(16,N);data[12]=.6
    ct=zeros(N,2)+.001
    pkt=zeros(N,20);ids=pkt.view(torch.int32);ids[:,:4]=-1;ids[:,0]=rows;pkt[:,4]=1
    orig=torch.tensor([[.2,-.1,1],[0,0,1],[0,0,0],[.6,0,1]],device='cuda')
    pkt[:,17:]=orig
    inv=zeros(1)+.01
    fn,audit=bind(X,status,rows,hist,data,ct,pkt,inv)
    fn()
    res=pkt[:,17:].cpu()
    print(res)
    torch.testing.assert_close(res[[0,2,3]],orig.cpu()[[0,2,3]])
    assert res[1,0]<0 and (res[:,:2].norm(dim=1)<=.6*res[:,2]+1e-6).all()
    assert audit.max().item()<1e-6
    print('PASS')
