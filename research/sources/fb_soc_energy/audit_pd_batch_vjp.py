"""Compare the production batch gradient against serial single-example VJPs on identical trials."""
import json
from pathlib import Path
import torch
import fb
from primal_dual import ResidualOperator
from per_sample import reduce_rows
from nedo.nn.network import LearnedOptimizer


def run():
    torch.manual_seed(317)
    root=next(Path('../..').glob('publish.*/dataset'))
    roots=[root/x for x in (root/'recorded_roots.txt').read_text().splitlines()]
    sampler=fb.RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True)
    net=LearnedOptimizer().cuda().train()
    out=Path('primal_dual_500k')
    net.load_state_dict(torch.load(out/'weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    fb.Operator=ResidualOperator
    with fb.Area() as area:
        sampler.area=area
        samples=sampler.sample_batch('moving_support_2_layers',batch_size=8,max_attempts=32)
        world=fb.WorldBatch(samples,net,8)
    world.prepare(range(8),range(8))
    edges=torch.cat([world.edges,world.edges.flip(0)],dim=1)
    graph=fb.SymmetricTritonGraph.build(edges,world.n)
    cache={}
    for key,dims in [('dx',(8,world.n,3)),('seed',(8,world.n,3)),('rows',(8,sum(p.numel() for p in net.parameters())))]:
        cache[key]=torch.empty(dims,device='cuda')
    def capture(dx,leaves,seed,valid,params):
        gs=torch.autograd.grad(dx,leaves,grad_outputs=seed)
        rows=torch.cat([value.flatten(1) for value in gs],dim=1)
        cache['dx'].copy_(dx.detach());cache['seed'].copy_(seed);cache['rows'].copy_(rows)
        mean,raw,unit=reduce_rows(rows,valid)
        for p,g in zip(params,(mean*len(valid)).split([p.numel() for p in params])):
            p.grad.copy_(g.view_as(p))
        return torch.stack((raw.max(),unit.norm(dim=1).amax(),mean.norm()))
    fb.backward_unit=capture
    def stats(a,b):
        a,b=a.double().flatten(1),b.double().flatten(1)
        return dict(relative=((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-20)).tolist(),
                    cosine=torch.nn.functional.cosine_similarity(a,b,dim=1).tolist())
    report=[]
    for outer in range(1,9):
        fb.pause_if_requested(torch.cuda.synchronize)
        order=torch.roll(torch.arange(8,device='cuda'),outer)
        feat=-torch.stack(world.rhs)[order][:,world.idx].clone()
        h=fb.History(*(t[order].clone() for t in (world.hist.last_gradient,world.hist.last_update,world.hist.log_scale)))
        valid,*_=world.run(order.tolist())
        if outer<3:continue
        st=world.stage
        world.stage=lambda fn:[fn(o) for o in world.owners]
        try:
            _,seed,*_=world.local.score(world,world.force())
        finally:
            world.stage=st
        pred=[];reference=[]
        for i in range(8):
            hist=fb.History(*(t[i:i+1] for t in (h.last_gradient,h.last_update,h.log_scale)))
            with torch.enable_grad():
                dx,_=fb.exact_step(net,feat[i:i+1],hist,world.mask,graph)
            pred.append(dx.detach()[0])
            gs=torch.autograd.grad(dx,list(net.parameters()),grad_outputs=seed[i:i+1])
            reference.append(torch.cat([g.reshape(-1) for g in gs]))
        mask=torch.tensor(valid,device='cuda',dtype=torch.bool)
        assert mask.any()
        ref=torch.stack(reference)
        expected=reduce_rows(ref,mask)[0]
        actual=torch.cat([p.grad.reshape(-1) for p in net.parameters()])/8
        report.append(dict(outer=outer,valid=valid,forward=stats(cache['dx'][mask],torch.stack(pred)[mask]),
                           physical_vjp=stats(cache['seed'][mask],seed[mask]),parameter_vjp=stats(cache['rows'][mask],ref[mask]),
                           reduced=stats(actual[None],expected[None])))
    (out/'batch_vjp_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for row in report:
        print(row['outer'],sum(row['valid']),max(row['physical_vjp']['relative']),max(row['parameter_vjp']['relative']),row['reduced'],flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        run()
