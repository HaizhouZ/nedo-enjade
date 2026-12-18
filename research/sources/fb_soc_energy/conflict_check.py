from evaluate import LearnedOptimizer,fb,torch,np,pause_if_requested
from dynamics_vjp import root,n,scatter,stencil,cosine
import csv
faces=torch.as_tensor(np.load('geom.npz')['f'].astype('int64'),device='cuda')
faces=faces[(faces<n).all(1)]
edges=torch.cat([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
edges=torch.unique(torch.cat([edges,edges.flip(1)]),dim=0)
graph=fb.SymmetricTritonGraph.build(edges.T.contiguous(),n)
mask=torch.zeros(n,dtype=torch.bool,device='cuda')
net=LearnedOptimizer().cuda().eval()
def unit(t):
    return torch.nn.functional.normalize(t,dim=-1)
def evaluate(model,path,avg):
    _,k,j=path.stem.split('_')
    with np.load(path) as d:
        force,g,dx,scale,z,merit,res,bulk=[torch.as_tensor(d[key],device='cuda') for key in ['force','last_g','last_dx','scale','z','grad','res','bulk']]
        old,post=[torch.from_numpy(d[key][d['same']]) for key in ('old','post')]
    dyn=torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cuda')
    step=stencil(post,z.cpu().double())
    K=old[:,8:17].double().reshape(-1,3,3)
    pair=(K@step[:,:,None]).squeeze(-1)
    recovery=scatter(old,pair).float().cuda()
    history=fb.History(g,dx,scale)
    y,_,params=fb.sample_step(net,-force,history,mask,graph)
    def back(seed):
        return torch.cat([v.flatten() for v in torch.autograd.grad(y,params,seed[None],retain_graph=True)]).double()
    gd,gm,gr,gb,gk=map(back,[dyn,merit,res,bulk,recovery])
    if int(j)==15 and collect:
        without.append(unit(gm-gk))
        return
    out=dict(model=model,frame=k,outer=j)
    def share(v):
        return (unit(gd)@v)/gm.norm()
    for name,val in [('total',gm),('bulk',gb),('direct',gr-gb),('balance',gr),('recovery',gk),('fb',gm-gr-gk)]:
        out[name]=share(val)
        out['cos_'+name]=cosine(gd,val)
    out['output_cos']=cosine(dyn.double(),merit.double())
    out['batch_cos']=cosine(gd,avg)
    slices={'scale_head':[],'direction_head':[],'trunk':[]}
    for (name,param),a,b in zip(net.named_parameters(),gd.split([v.numel() for v in net.parameters()]),gm.split([v.numel() for v in net.parameters()])):
        group=name.split('.')[0]
        slices[group if group in slices else 'trunk'].append(a@b)
    for key,values in slices.items():
        out[key]=sum(values)/(gd.norm()*gm.norm())
    if int(j)==15:
        with torch.no_grad():
            weights=list(net.parameters())
            base=torch.nn.utils.parameters_to_vector(weights).clone()
            shifts={}
            for key,direction in [('merit',unit(gm)),('batch',unit(avg)),('dyn',unit(gd)),('noK',unit(gm-gk)),('sharedDyn',shared_dyn),('noKmean',shared_noK)]:
                for sign in [-1,1]:
                    vals=(base+sign*1e-4*direction.float()).split([v.numel() for v in weights])
                    torch._foreach_copy_(weights,[a.view_as(v) for a,v in zip(vals,weights)])
                    moved=fb.exact_step(net,-force,history,mask,graph)[0][0]
                    shifts[key+str(sign)]=(moved-y[0]).cpu().numpy()
            torch._foreach_copy_(weights,[a.view_as(v) for a,v in zip(base.split([v.numel() for v in weights]),weights)])
            np.savez(root/f'shift_{model}_{k}.npz',**shifts)
    return {key:float(v) if torch.is_tensor(v) else v for key,v in out.items()}

with open('segmented/ablate_recovery.csv','w') as f:
    for model in ('clip','linear'):
        if model=='linear':
            import linear_input
            linear_input.activate()
        folder='train' if model=='clip' else 'linear500k'
        net.load_state_dict(torch.load(folder+'/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
        a=np.load(root.parent/f'compat_{model}.npz')
        grads=unit(torch.from_numpy(a['merit']).cuda())
        means={j:grads[a['j']==j].mean(0) for j in range(10,16)}
        without=[]
        collect=True
        shared_dyn=unit(unit(torch.from_numpy(a['dyn'][a['j']==15]).cuda()).mean(0))
        for path in sorted(root.glob(model+'_*_15.npz')):
            evaluate(model,path,means[15])
        shared_noK=unit(torch.stack(without).mean(0))
        collect=False
        for path in sorted(root.glob(model+'_*_15.npz')):
            pause_if_requested(torch.cuda.synchronize)
            row=evaluate(model,path,means[int(path.stem.split('_')[-1])])
            if f.tell()==0:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
