"""Real training batch VJP comparison, no optimizer or weight updates."""
import fb,torch,csv,os,sys
from check import model,rel,flat,root
from dataclasses import replace
from nedo.nn.network import MeshGraph
from nedo.state import History
from training.triton_layer_norm import fuse_layer_norms
from pathlib import Path
from copy import deepcopy
def audit(name):
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 cfg=replace(cfg,solver=replace(cfg.solver,initialization='adaptive'),train=replace(cfg.train,pool_size=8,batch_size=8))
 gen=torch.Generator().manual_seed(cfg.seed)
 torch.manual_seed(cfg.seed)
 net=model(name).train()
 ref=deepcopy(net)
 fuse_layer_norms(net)
 pool=fb.Pool(cfg,net,torch.device('cuda:0'),gen)
 records=[]
 for family in range(2):
    if family:pool.rotate()
    w=pool.world;n=w.n
    graph=MeshGraph.build(torch.cat([w.edges,w.edges.flip(0)],dim=1),n)
    # Same sorted adjacency as official training. Forward reduction order matters.
    graph=MeshGraph(w.graph.neighbors[:w.edges.shape[1]*2].clone(),w.graph.row_ptr[:n+1].clone())
    assert graph.neighbors.max()<n and graph.row_ptr[-1]==len(graph.neighbors)
    ptr=w.graph.row_ptr; nbr=w.graph.neighbors
    for i in range(8):
        assert torch.equal(nbr[i*len(graph.neighbors):(i+1)*len(graph.neighbors)],graph.neighbors+i*n)
        assert torch.equal(ptr[i*n:(i+1)*n+1],graph.row_ptr+i*len(graph.neighbors))
    for j in range(1,7):
        ids=torch.randperm(8,generator=gen).tolist()
        pre=torch.stack([w.backend.outputs[o][:n] for o in w.owners])
        h=w.hist.clone()
        valid,finite,_,_=w.run(ids,True)
        assert finite and torch.isfinite(pre).all()
        test=flat(net).clone()
        ix=torch.tensor(ids,device='cuda')
        assert torch.equal(w.sel,ix)
        assert torch.equal(-pre,w.hist.last_gradient)
        dx=w.hist.last_update
        ref.zero_grad(set_to_none=True)
        acts=[];logs=[];duals=[];vjp=[]
        for idx,o in enumerate(w.owners):
            s=slice(idx,idx+1)
            d,h2=ref(gradient=-pre[s],history=History(h.last_gradient[s],h.last_update[s],h.log_scale[s]),graph=graph,pinned=w.mask)
            acts.append(d.detach());logs.append(h2.log_scale.detach())
            op=w.local.contacts[o]
            g=w.local.frozen[o][1]+op.g[:n]
            if not valid[ids.index(idx)]:g=torch.zeros_like(g)
            duals.append(op.metric.sum().item())
            vjp.append(g.norm().item())
            d.backward(g[None])
        compare=flat(ref)
        metrics=dict(arm=name,source=pool.source,n=n,j=j,graph=w.capture is not None,fast=w.fast,valid=sum(valid),vjp_norm=max(vjp),max_soc_J=max(duals),grad_rel=rel(test,compare),grad_cos=float(torch.nn.functional.cosine_similarity(test.double(),compare.double(),dim=0)),dx_rel=rel(dx,torch.cat(acts)),log_scale_max=float((w.hist.log_scale-torch.cat(logs)).abs().max()))
        records.append(metrics)
        print(metrics,flush=True)
        if not all(valid):break
 with (root/name/'real.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=records[0].keys());wr.writeheader();wr.writerows(records)
if __name__=='__main__':
 with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):audit(sys.argv[1])
