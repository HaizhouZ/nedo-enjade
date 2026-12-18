"""Direct second-output measurement. Single temporary update at a time, with frozen input."""
from diag_updates import *
@torch.no_grad()
def main():
    src,ini=sources()
    tag=lambda k:f'{arm}/run/weights_{k:06d}.pt'
    w,probe,net=build(tag(6000),src)
    alpha=torch.ones((),device='cuda')
    def reset(k):
        probe.prepare(k)
        w.prepare([0],[0])
    for j in range(2):
        reset(605);step(w,net,alpha,score=False);w.warm+=1
    f=make_replay(lambda:step(w,net,alpha,score=False))
    pairs=torch.load(f'diagnosis/{arm}_grads.pt',map_location='cpu',weights_only=True)
    results=[]
    for k in (6000,400000):
        net.load_state_dict(torch.load(tag(k),map_location='cpu',weights_only=True)['network'])
        data=[]
        for i,fr in enumerate(range(605,1201,10)):
            reset(fr)
            if f()['ok']:
                data.append((-w.force(),w.hist.clone(),local_units(w.context,torch.stack(w.contact_stiffness))))
        x,h,q=map(torch.clone,data[0])
        def run():
            return rms(net(gradient=x,history=h,q=q,pinned=w.mask,graph=w.graph))
        for _ in range(3):run()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        cg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg,stream=stream):
            out=run()
        def eval60():
            values=[]
            for a,b,c in data:
                x.copy_(a);h.copy_(b);q.copy_(c)
                cg.replay()
                values.append(out.clone())
            return torch.stack(values)
        norm=eval60()
        trace=list(csv.DictReader(open(f'diagnosis/{arm}_trace.csv')))
        expected=[float(z['b_raw']) for z in trace if int(z['ck'])==k and float(z['a_ok'])]
        print(arm,k,len(data),'max ref relative error',np.max(np.abs(norm.cpu().numpy()/expected-1)),flush=True)
        assert np.allclose(norm.cpu().numpy(),expected,rtol=.0002,atol=1e-8)
        origin=parameters_to_vector(net.parameters()).clone()
        for name,ck,t,b,r,u in pairs:
            if ck!=k:continue
            record=dict(arm=arm,k=k,source=name,t=t,live=b)
            for method,grad in [('raw',r.cuda()),('unit',u.cuda())]:
                for p,y,v in zip(net.parameters(),origin.split([p.numel() for p in net.parameters()]),grad.split([p.numel() for p in net.parameters()])):
                    p.copy_(y.view_as(p))
                    p.grad=v.view_as(p)
                opts=optim.build_optimizers(net,CONFIG)
                for obj in opts.values():
                    for group in obj.param_groups:group['lr']=optim.learning_rate(CONFIG,k)
                    obj.step()
                rel=eval60()/norm-1
                record.update({method+'_'+s:float(v) for s,v in dict(avg=rel.mean(),med=rel.median(),pos=(rel>0).float().mean()).items()})
            results.append(record)
        save(f'diagnosis/{arm}_direct.csv',results)
        rows=[z for z in results if z['k']==k]
        print(arm,k,len(rows),[(p,sum(z[p+'_avg']>0 for z in rows),np.median([z[p+'_avg'] for z in rows])) for p in ('raw','unit')],flush=True)
        del cg
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
