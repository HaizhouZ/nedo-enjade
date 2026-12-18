from dynamics_vjp import energy,scatter,stencil,dot,n,torch,np,Path,csv,analyze
root=Path('segmented/dyn_step')

def score(path):
    with np.load(path) as arrays:
        d={key:torch.from_numpy(value) for key,value in arrays.items()}
    x=d['trial'].double()
    step=d['next_step'].double()
    packet=d['post']
    normal=torch.nn.functional.normalize(d['post_state'][:,4:7].double(),dim=1)
    data=d['data'].double()
    mu=data[:,12]
    old=d['post_state'][:,:3].double()
    rho=d['c'].double()*d['q']
    width=d['width']
    load=dot(old,normal)
    tangent=old-load[:,None]*normal
    y=stencil(packet,x)
    u=stencil(packet,step)
    def recover(alpha):
        rel=y+alpha*u
        gap=dot(rel,normal)-data[:,15]
        slip=rel-data[:,:3]
        slip=slip-normal*dot(normal,slip)[:,None]
        a=rho*load-gap-mu*slip.norm(dim=1)
        b=tangent*(rho/mu)[:,None]-slip*mu[:,None]
        length=b.norm(dim=1)
        def root_force(z,m):
            return torch.where(z<width*(m+1),z/((m+1)*rho),(z-width)/(m*rho)).relu()
        stick=root_force(a,1)
        slide=length>rho*stick
        force=torch.where(slide,root_force(a+length,2),stick)
        shear=mu*torch.where(slide,force,length/rho)
        return force[:,None]*normal+b*(shear/length.clamp_min(1e-30))[:,None]
    def shell(alpha):
        pos=x[:n]+alpha*step[:n]
        pos.requires_grad_(True)
        return torch.autograd.grad(energy(pos),pos,create_graph=pos.grad_fn is not None)[0]
    baseline=shell(0.)
    def residual(alpha):
        bulk=d['bulk'].double()+d['mass']*90000*alpha*step[:n]+shell(alpha)-baseline
        return bulk-scatter(packet,recover(alpha))
    factors=[0.,.125,.25,.375,.5,.625,.75,.875,1.,1.125,1.25,1.5,2.]
    values=[float(residual(t).norm()/np.sqrt(n)) for t in factors]
    best=int(np.argmin(values))
    return dict(before=float(d['res'].norm()/np.sqrt(n)),after=float(d['next_res'].norm()/np.sqrt(n)),
                best=values[best],factor=factors[best],zero=values[0],full=values[8])

if __name__=='__main__':
    with open('segmented/scan.csv','w') as f:
        for i,path in enumerate(sorted(root.glob('*_*_*.npz'))):
            model,k,j=path.stem.split('_')
            if int(j)<13:continue
            row=dict(model=model,frame=k,outer=j,**score(path))
            if f.tell()==0:
                print(row,flush=True)
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if i%20==0:f.flush()
