"""CUDA Graph forward/backward time on real five-layer connectivity, batch 8."""
import torch, numpy as np
from pathlib import Path
from graph_policy import GraphPolicy
from triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
def run():
    data=np.load('rotation/geom.npz')
    n=len(data['x'])
    f=torch.as_tensor(data['f'],device='cuda').long()
    e=torch.cat((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    e=torch.unique(torch.cat((e,e.flip(1))),dim=0).T
    b=8
    g=SymmetricTritonGraph.build(torch.cat([e+n*i for i in range(b)],1),n*b)
    r=torch.randn(b,n,3,device='cuda')
    d=1000+torch.rand_like(r)*100
    for model in ['linear-axis-soc','mamba-axis-soc']:
        net=GraphPolicy(model).cuda()
        net.load_state_dict(torch.load('remote/'+model+'/weights_006000.pt',map_location='cpu',weights_only=True)['network'])
        state=net.empty(b,n,r)
        for fast in [False,True]:
            torch.backends.cuda.matmul.allow_tf32=fast
            def step():
                net.zero_grad(set_to_none=True)
                y,future=net(r,r,r/d,d,g,state)
                y.backward(r)
            for _ in range(4):step()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
            for _ in range(10):graph.replay()
            t=[torch.cuda.Event(enable_timing=True) for _ in range(11)]
            for x in t:
                x.record()
                for _ in range(25):graph.replay()
            torch.cuda.synchronize()
            print(model,b,n,fast,np.median([a.elapsed_time(c)/25 for a,c in zip(t,t[1:])]),'ms')
            del graph
with torch.cuda.stream(torch.cuda.Stream()):run()
