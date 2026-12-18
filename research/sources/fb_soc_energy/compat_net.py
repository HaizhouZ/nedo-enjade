from evaluate import LearnedOptimizer,fb,torch,np,pause_if_requested
from pathlib import Path
import csv
from dynamics_vjp import cosine,root,n
faces=torch.as_tensor(np.load('geom.npz')['f'].astype('int64'),device='cuda')
faces=faces[(faces<n).all(1)]
edges=torch.cat([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
edges=torch.unique(torch.cat([edges,edges.flip(1)]),dim=0)
graph=fb.SymmetricTritonGraph.build(edges.T.contiguous(),n)
mask=torch.zeros(n,dtype=torch.bool,device='cuda')
net=LearnedOptimizer().cuda().eval()
with open('segmented/compat_net.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow('model frame outer cos_param dyn_rotation merit_rotation mismatch'.split())
    for model in ('clip','linear'):
        if model=='linear':
            import linear_input
            linear_input.activate()
        folder='train' if model=='clip' else 'linear500k'
        net.load_state_dict(torch.load(folder+'/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
        records=[]
        for path in sorted(root.glob(model+'_*.npz')):
            pause_if_requested(torch.cuda.synchronize)
            _,k,j=path.stem.split('_')
            with np.load(path) as d:
                force,g,dx,scale,z,x,m,merit=[torch.as_tensor(d[key],device='cuda') for key in ['force','last_g','last_dx','scale','z','trial','mass','grad']]
            dyn=torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cuda')
            rot=torch.stack((-x[:n,1],x[:n,0],x[:n,2]*0),1)*m
            y,_,params=fb.sample_step(net,-force,fb.History(g,dx,scale),mask,graph)
            def backward(seed):
                return torch.cat([v.flatten() for v in torch.autograd.grad(y,params,seed[None],retain_graph=True)]).double()
            gd,gm,gr=map(backward,[dyn,merit,rot])
            pred=y[0].detach()
            alpha=(pred*z[:n]).sum()/pred.square().sum()
            writer.writerow([model,k,j,*torch.stack([cosine(gd,gm),cosine(-gd,gr),cosine(-gm,gr),(alpha*pred-z[:n]).abs().max()]).tolist()])

            records.append((int(k),int(j),gd.cpu().numpy(),gm.cpu().numpy(),alpha.item()))
        k,j,gd,gm,alpha=map(np.array,zip(*records))
        np.savez(root.parent/f'compat_{model}.npz',k=k,j=j,dyn=gd,merit=gm,alpha=alpha)
