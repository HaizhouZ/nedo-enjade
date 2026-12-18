import fb
from exact import *
from types import SimpleNamespace
from pathlib import Path
import numpy as np
torch.set_num_threads(1)
results=[]
for file in sorted(Path('../fb_olddual/actual').glob('*.pt')):
    d=torch.load(file,map_location='cpu',weights_only=True)
    p=d['pre'];X=p['X'].cuda();D=torch.zeros_like(X);D[:len(d[300]['dx'])]=d[300]['dx'].cuda()
    size=len(p['pkt']);cap=4096;assert size<=cap
    def buf(t):
        b=t.new_zeros(cap,*t.shape[1:]);b[:size]=t;return b.cuda()
    st=torch.tensor([0,size],device='cuda',dtype=torch.int32);rows=torch.arange(cap,device='cuda',dtype=torch.int32)
    inputs=[st,rows,rows,buf(p['st']),buf(p['data']).T.contiguous(),buf(p['c']),buf(p['ct']),buf(p['pkt'])]
    I=torch.zeros(1024,device='cuda');I[Field.mesh_width]=d['width'];I[Field.fb_inverse]=d['inv']
    op=SimpleNamespace(inputs=inputs,x=X,signal=torch.zeros_like(X),cap=cap,N=len(X),i=I.view(torch.int32))
    mesh(op,D,True)
    A,O=[b[:size].double() for b in op.buf]
    ref=O[:,3];work=(O[:,:3]*A[:,20:23]).sum(1)
    old=torch.zeros_like(X)
    endpoint_mesh[(32,)](op.i,X,D,*inputs,old,False,True,cap,len(X),Field.fb_inverse,Field.mesh_width)
    results.append(torch.stack([ref.square().sum(),(ref-work).square().sum(),op.signal.double().square().sum(),(op.signal-old).double().square().sum(),(op.signal.double()*D).sum()-ref.sum(),ref.abs().sum(),(A[:,10]>0).sum()]).cpu().numpy())
    if len(results)%30==0:print(len(results),flush=True)
a=np.array(results);np.savetxt('audit.csv',a,delimiter=',')
r=a.sum(0);print('states',len(a),'active',r[6],'work rel L2',np.sqrt(r[1]/r[0]),'scatter abs rel',abs(a[:,4]).sum()/r[5],'old vector rel L2',np.sqrt(r[3]/r[2]),flush=True)
assert len(a)==180 and r[1]<1e-9*r[0] and abs(a[:,4]).sum()<1e-4*r[5]
