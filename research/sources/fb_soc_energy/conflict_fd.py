from dynamics_vjp import root,n,energy,scatter,stencil,pad,dot,torch,np,csv

def check(path):
    _,model,k=path.stem.split('_')
    with np.load(root/f'{model}_{k}_15.npz') as arrays:
        d={key:torch.from_numpy(arrays[key]) for key in arrays.files}
    shifts=np.load(path)
    same=d['same']
    old=d['old'][same]
    post=d['post'][same]
    normal=torch.nn.functional.normalize(d['state'][same,4:7].double(),dim=1)
    lam=d['state'][same,:3].double()
    load=dot(lam,normal)
    shear=lam-load[:,None]*normal
    data=d['predata'][same].double()
    rho=d['pre_c'][same].double()*d['q']
    width=d['width']
    mu=data[:,12]
    y=stencil(old,d['pretrial'].double())+stencil(old,d['z'].double())
    def recovery(rel):
        gap=dot(normal,rel)-data[:,15]
        s=rel-data[:,:3]
        s=s-normal*dot(normal,s)[:,None]
        a=rho*load-gap-mu*s.norm(dim=1)
        b=shear*(rho/mu)[:,None]-s*mu[:,None]
        length=b.norm(dim=1)
        def load_root(z,m):
            return torch.where(z<width*(m+1),z/((m+1)*rho),(z-width)/(m*rho)).relu()
        stick=load_root(a,1)
        slide=length>rho*stick
        L=torch.where(slide,load_root(a+length,2),stick)
        t=mu*torch.where(slide,L,length/rho)
        return normal*L[:,None]+b*(t/length.clamp_min(1.e-30))[:,None]
    def elastic(x):
        x=x.requires_grad_()
        return torch.autograd.grad(energy(x),x)[0]
    trial=d['trial'][:n].double()
    before=elastic(trial)
    initial=recovery(y)
    r=d['res'].double()
    out=dict(model=model,frame=k,base=float(r.norm()/n**.5))
    for key in shifts.files:
        change=torch.from_numpy(shifts[key]).double()
        force=recovery(y+stencil(old,pad(change,d)))
        moved=r+change*d['mass']*90000+elastic(trial+change)-before-scatter(post,force-initial)
        out[key]=float(moved.norm()/n**.5)
        out['work'+key]=float(dot(change,d['grad']).sum())
    return out

with open(root.parent/'conflict_fd.csv','w') as f:
    for path in sorted(root.glob('shift_*.npz')):
        row=check(path)
        if f.tell()==0:
            writer=csv.DictWriter(f,fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
