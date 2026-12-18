"""One optimizer update on eight fixed rotating-sphere outer states."""
from copy import deepcopy
import json
import torch
from pd_load_probe import fb, out, pause_if_requested
from per_sample import reduce_rows


def row_before(state):
    history=fb.History(*(t.clone() for t in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
    with torch.enable_grad():
        dx,_,params=fb.sample_step(state.net,-state.force().clone(),history,state.mask,state.graph)
    return dx,params


def row_after(state,line,tape,op):
    dx,params=tape
    _,g,_,_,_,r=state.local.score(state,state.force())
    g=g.clone()
    original=op.rhs[:state.n].clone()
    op.rhs[:state.n].zero_()
    g_soc=state.local.score(state,state.force())[1].clone()
    op.rhs[:state.n].copy_(-r[0].mean(0))
    g_net=state.local.score(state,state.force())[1]-g_soc
    op.rhs[:state.n].copy_(original)
    alpha=line.stats[0,0]
    torch.testing.assert_close(dx.detach()[0]*alpha,op.z[:state.n],rtol=2e-3,atol=2e-8)
    def pullback(seed, retain):
        grads=torch.autograd.grad(dx,params,(alpha*seed).float(),retain_graph=retain)
        return torch.cat([v.reshape(-1) for v in grads])
    return pullback(g,True),pullback(g_net,False)


def compare(frame,state,line,op,restore,rows):
    net=state.net
    saved=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
    cfg=fb.load_train_config(fb.Path(fb.os.environ['O'])/'train.yaml').train
    assert saved['step']==500000
    for name,p in net.state_dict().items():
        torch.testing.assert_close(p.cpu(),saved['network'][name],rtol=0,atol=0)
    def trial():
        pause_if_requested(torch.cuda.synchronize)
        restore()
        state.step(False)
        assert state.result[0]
        _,_,dyn,_,_,force=state.local.score(state,state.force())
        f=-force[0].double()
        return dict(loss_N2=float(dyn),force_rms_N=float(f.norm()/state.n**.5),
                    net_force_N=f.sum(0).tolist(),alpha=float(line.stats[0,0]))
    restore()
    tape=row_before(state)
    baseline=trial()
    full,net_force=zip(*[*rows,row_after(state,line,tape,op)])
    rows=torch.stack(full)
    net_rows=torch.stack(net_force)
    assert len(rows)==8
    mask=torch.ones(len(rows),dtype=torch.bool,device=rows.device)
    mean,raw,_=reduce_rows(rows,mask)
    amplified=reduce_rows(rows*100,mask)[0]
    _,_,net_unit=reduce_rows(net_rows,mask)
    _,_,full_unit=reduce_rows(rows,mask)
    balanced=reduce_rows(full_unit+net_unit,mask)[0]
    rates=[fb.runner.learning_rate(cfg,saved['step']),1e-5,1e-4]
    record=dict(frame=frame,outer=15,gradient_states=list(range(8,16)),baseline=baseline,
                raw_norms=raw.tolist(),batch_norm=float(mean.norm()),
                scale100_relative_difference=float((amplified-mean).norm()/mean.norm()),rates=[])
    variants=[('original',r,mean) for r in rates]+[('balanced_net',r,balanced) for r in [rates[-1],3*rates[-1]]]
    for mode,rate,batch_gradient in variants:
        net.load_state_dict(saved['network'])
        optimizers=fb.runner.build_optimizers(net,cfg)
        for key,optimizer in optimizers.items():
            optimizer.load_state_dict(deepcopy(saved['optimizers'][key]))
        opt=fb.runner.GraphedOptimizers(optimizers,net,rows.device,len(rows))
        opt.set_lr(rate)
        ps=list(net.parameters())
        before=[p.clone() for p in ps]
        for p,grad in zip(ps,(batch_gradient*len(rows)).split([p.numel() for p in ps])):
            p.grad=grad.reshape_as(p).clone()
        opt.step([p.grad for p in ps],len(rows))
        metrics=trial()
        metrics.update(mode=mode,lr=rate,parameter_step_norm=float(torch.cat([(p-a).flatten() for p,a in zip(ps,before)]).norm()))
        record['rates'].append(metrics)
    net.load_state_dict(saved['network'])
    record['repeat_baseline']=trial()
    print(json.dumps(record),flush=True)
    (out/f'update_size_{frame}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
