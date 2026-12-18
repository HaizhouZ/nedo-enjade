"""CPU-only paired tests of the FB 350k direction head in a frozen StVK tangent."""
from nonlinearity import (Membrane, compile_cpu, tensor, evaluate, projected_basis, projected_step,
                          torch, np, sp, mm, CASES, HZ, mp, root, sys, csv, math)
from sweep import net
from nedo.nn.network import soft_clip
from nedo.state import History
from scipy.sparse.linalg import spsolve
import copy
dest=root/'learning'
class Action(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, A):
        ctx.A=A
        return torch.from_numpy(A@x.detach().numpy().ravel()).reshape_as(x).to(x.dtype)
    @staticmethod
    def backward(ctx, grad):
        return Action.apply(grad,ctx.A.T),None

def rms(x):return x.square().mean().sqrt()
def unit(x):return x/rms(x).clamp_min(1e-12)
def cosine(x,y):return float(torch.nn.functional.cosine_similarity(x.detach().reshape(-1),y.detach().reshape(-1),dim=0,eps=1e-24))

class Problem:
    def __init__(self,obj,hz):
        self.obj=obj
        self.mass=obj.mass*hz**2
        _,self.H=evaluate(obj,obj.e,0.,self.mass,1.)
        self.diag=tensor(self.H.diagonal())
        self.e=torch.from_numpy(obj.e.copy()).view(1,-1,3)
        self.mask=torch.zeros(self.e.shape[1],dtype=torch.bool)
        self.context=torch.full_like(self.diag[:,:,:1],math.log2(120/hz)/2)
        self.graph=obj.graph
        ix=np.arange(len(obj.e)).reshape(-1,3)
        b=np.asarray(self.H[ix.ravel().repeat(3),np.tile(ix,(1,3)).ravel()]).reshape(-1,3,3)
        self.inv=torch.tensor(np.linalg.inv(b),dtype=torch.float32)
    def start(self):
        return self.e,torch.zeros_like(self.diag),torch.zeros_like(self.diag)
    def grad(self,e):
        # Identical accumulation order to the previous CPU experiment.
        return (Action.apply(e,self.obj.K)+torch.from_numpy(self.mass).view_as(e)*e).float()
    def energy(self,e):
        return float(.5*(e.detach()*Action.apply(e.detach(),self.H)).sum())
    def direction(self,model,g,prev,last):
        if model=='jac':return -g/self.diag
        if model=='block':return -torch.einsum('nij,bnj->bni',self.inv,g)
        if model=='frozen':return infer(g,prev,last,self.context,self.diag,self.graph.neighbors,self.graph.row_ptr)
        if g.requires_grad or prev.requires_grad or last.requires_grad:
            # Same forward as active_energy_features, keep history and physical gradients live for BPTT.
            w=g/self.diag
            node_peak=w.abs().amax(-1,keepdim=True)
            peak=node_peak.amax(1,keepdim=True)
            active=node_peak>peak*1e-6
            scaled=w/torch.where(peak>0,peak,1)
            scale=peak*(scaled.square().masked_fill(~active,0).sum()/(3*active.sum()).clamp_min(1)).sqrt()
            scale=torch.where(scale>0,scale,1)
            f=torch.cat([soft_clip(w/scale),soft_clip(prev/self.diag/scale),soft_clip(last/scale),self.context],-1)
            return model.encode(f[0],self.graph)[1][None]
        return model(gradient=g,history=History(prev,last,None),pinned=self.mask,graph=self.graph,
                     node_context=self.context,local_curvature=self.diag)[0]
    def step(self,state,model):
        e,prev,last=state
        g=self.grad(e)
        d=-e.float() if model=='newton' else self.direction(model,g,prev,last)
        u,v,second=projected_basis(d,last)
        s=projected_step(u,v,second,g,Action.apply(u.detach(),self.H),Action.apply(v.detach(),self.H))
        return e+s.double(),g,s

def error(e):return float(e.detach().square().sum(-1).mean().sqrt()*1000)
def derivatives(q,state):
    pars=list(net.parameters())
    post=q.step(state,net)
    def vjp(t,adj,keep):
        v=torch.autograd.grad(t,pars,adj,retain_graph=keep)
        return torch.cat([p.ravel() for p in v])
    g1=vjp(post[2],unit(q.grad(post[0].detach())),True)
    g2=vjp(post[2],unit(post[0].detach()).float(),False)
    return dict(cos=cosine(g1,g2),train_norm=float(g1.norm()),pos_norm=float(g2.norm()))
def process(i):
    obj=Membrane(i)
    rows=[]
    for hz in HZ:
        q=Problem(obj,hz)
        st=q.start()
        for j in range(51):
            if j in (0,9,20,39):
                metrics=derivatives(q,st)
                with torch.no_grad():
                    E=q.energy(st[0])
                    for method in ('frozen','jac','block','newton'):
                        post=q.step(st,method)
                        row=dict(frame=i,hz=hz,kappa=1+obj.lam/hz**2,k=j+1,method=method,
                                 pre_mm=error(st[0]),initial_energy=E,post_mm=error(post[0]),
                                 post_energy=q.energy(post[0]),force_rms=float(rms(q.grad(post[0]))),**metrics)
                        row['gain']=E-row['post_energy']
                        row['capture']=row['gain']/E
                        for k in range(30):
                            post=q.step(post,'frozen')
                        row['future_mm']=error(post[0]);row['future_energy']=q.energy(post[0])
                        rows.append(row)
            if j<50:
                with torch.no_grad():st=q.step(st,'frozen')
        print(i,hz,error(st[0]),flush=True)
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
    return rows
if __name__=='__main__':
    infer=compile_cpu()
    with mp.get_context('fork').Pool(4) as pool,open(dest/'paired.csv','w') as f:
        w=None
        for rows in pool.imap_unordered(process,CASES):
            if w is None:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
            w.writerows(rows);f.flush()
