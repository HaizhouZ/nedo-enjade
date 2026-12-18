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
from dynamics_vjp import energy, pad, dot

def test(path):
    model,k,j=path.stem.split('_')
    with np.load(path) as arrays:
        d={name:torch.from_numpy(arrays[name]) for name in arrays.files}
    def cuda(key):
        return d[key].cuda()
    hist=fb.History(cuda('last_g'),cuda('last_dx'),cuda('scale'))
    pred,_,params=fb.sample_step(net,-cuda('force'),hist,mask,graph)
    def back(v):
        grads=torch.autograd.grad(pred,params,v.float().cuda()[None],retain_graph=True)
        return torch.cat([t.flatten() for t in grads]).double()
    matched=d['same']
    old=d['old'][matched]
    post=d['post']
    normals=torch.nn.functional.normalize(d['state'][matched,4:7].double(),dim=1)
    old_data=d['predata'][matched].double()
    mu=old_data[:,12]
    width=d['width']
    rho=d['pre_c'][matched].double()*d['q']
    incoming=d['state'][matched,:3].double()
    L=dot(incoming,normals)
    T=(incoming-L[:,None]*normals)/mu[:,None]
    e=torch.zeros(n,3,dtype=torch.double,requires_grad=True)
    rel=stencil(old,d['pretrial'].double())+stencil(old,d['z'].double()+pad(e,d))
    g=dot(rel,normals)-old_data[:,15]
    s=rel-old_data[:,:3]
    s=s-dot(s,normals)[:,None]*normals
    speed=s.norm(dim=1)
    hard=g<=-width
    limit=(-g/rho).relu()
    limit_t=-limit[:,None]*s/speed.clamp_min(1e-30)[:,None]
    possible=not hard.any() and not ((g<0)&(speed<1e-12)).any()
    def recover(load,tang):
        a=rho*load-g-mu*speed
        b=rho[:,None]*tang-mu[:,None]*s
        r=b.norm(dim=1)
        def root_force(z,m):
            return torch.where(z<width*(m+1),z/((m+1)*rho),(z-width)/(m*rho)).relu()
        stick=root_force(a,1)
        slide=r>rho*stick
        force=torch.where(slide,root_force(a+r,2),stick)
        return force,b*(torch.where(slide,force,r/rho)/r.clamp_min(1e-30))[:,None]
    x=d['trial'].double()
    elastic=torch.autograd.grad(energy(x[:n]+e),e,create_graph=True)[0]
    bulk=d['bulk'].double()+90000*d['mass']*e+elastic-elastic.detach()
    normal=torch.nn.functional.normalize(d['post_state'][:,4:7].double(),dim=1)
    data=d['data'].double()
    friction=data[:,12]
    c=d['c'].double()
    y=stencil(post,x+pad(e,d))
    slip=y-data[:,:3]
    slip=slip-dot(normal,slip)[:,None]*normal
    gap=dot(y,normal)-data[:,15]
    step=stencil(post,d['z'].double()+pad(e,d))
    def derivative(v):
        return torch.autograd.grad(v,e,retain_graph=True)[0]
    original=back(torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu'))
    baseline=back(d['grad'])
    if not possible:
        return
    L,T=recover(L,T)
    once=L[:,None]*normals+mu[:,None]*T
    fixed=limit[:,None]*normals+mu[:,None]*limit_t
    for label,forward,backward in [('one_one',once,once),('one_limit',once,fixed),('limit_one',fixed,once),('limit_limit',fixed,fixed)]:
        lam=torch.zeros_like(normal)
        lam[matched]=forward.detach()+(backward-backward.detach())
        res=bulk-scatter(post,lam)
        dyn=derivative(.5*res.square().sum())
        load=dot(lam,normal)
        tangent=lam-normal*load[:,None]
        a=c.sqrt()[:,None]*torch.cat([load[:,None],tangent/friction[:,None]],1)
        gap_fb=gap+(d['q']*c*load).clamp_max(width)+friction*slip.norm(dim=1)
        b=torch.cat([gap_fb[:,None],friction[:,None]*slip],1)/c.sqrt()[:,None]
        z=dot(a,a)+dot(b,b)
        h=2*(a[:,:1]*a[:,1:]+b[:,:1]*b[:,1:])
        length=h.norm(dim=1)
        root=((z+length).clamp_min(1e-40).sqrt()+(z-length).clamp_min(1e-40).sqrt())/2
        phi=torch.cat([root[:,None],h/(2*root[:,None])],1)-a-b
        work=derivative(-dot(lam,step).sum())+d['bulk'].double()
        merit=work+derivative(.5*phi.square().sum())
        gd,gm,gr=map(back,[dyn,merit,res.detach()])
        values=[cosine(original,gm),cosine(gd,gm),cosine(gd,gr),cosine(original,gd),cosine(baseline,gm),
                res.norm()/n**.5,gd.norm(),gm.norm(),L[hard].sum()]
        assert all(torch.isfinite(v).item() for v in values)
        yield [model,k,j,label,int(hard.sum()),*map(lambda v:v.item(),values)]

with open('segmented/dual_swap.csv','w',buffering=1) as file:
    writer=csv.writer(file)
    writer.writerow('model frame outer iterations hard original_cos cos cos_balance dyn_vs_one merit_vs_one rms dyn_norm merit_norm hard_load'.split())
    for model in ['clip','linear']:
        if model=='linear':
            import linear_input
            linear_input.activate()
        folder='train' if model=='clip' else 'linear500k'
        net.load_state_dict(torch.load(folder+'/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
        for j in (15,10):
            for path in sorted(root.glob(f'{model}_*_{j}.npz')):
                pause_if_requested(torch.cuda.synchronize)
                writer.writerows(test(path))
