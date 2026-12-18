# Reuse environment without invoking training. At the boundary, compare cotangents
# propagated into the parameters used by the first three actor calls only.
from rl_cpu import *
from rl_cpu import run_with_history as run
state=torch.load((root/'rl'/f'critic{seed}.pt'),map_location='cpu',weights_only=True)
actor.load_state_dict(state['actor']);critic.load_state_dict(state['critic']);critic.requires_grad_(False)
later=copy.deepcopy(actor).requires_grad_(False)
@torch.enable_grad()
def audit(q,st,i,hz,t):
    if t not in (0,3):return
    early=0
    for k in range(3):
        st=step(q,st,k)
        c=cost(q,st[0])
        early=early+gamma**k*c
    a=critic(feats(q,st,c,9)).squeeze()
    flat=c*horizon(9)*gamma**3
    true=0
    for k in range(3,12):
        st=q.step(st,later)
        true=true+gamma**k*cost(q,st[0])
    def grad(L):
        return torch.cat([v.flatten() for v in torch.autograd.grad(L,tuple(actor.parameters()),retain_graph=True)]).detach().double()
    g=grad(early);r=grad(true);h=grad(flat*.5);b=grad(flat*a)
    w.writerow([i,hz,t,a.item(),(true/flat).item(),cosine(g,g+r),cosine(g+h,g+r),cosine(g+b,g+r),cosine(h,r),cosine(b,r),cosine(grad(flat*a.detach())+g,g+r)])
with torch.no_grad(),open(out.with_suffix('.csv'),'w') as file:
    w=csv.writer(file);w.writerow('i hz frame estimate actual short constant critic tail_const tail_critic stopfactor'.split())
    for i in test_ids:
        for hz in rates:run(i,hz,1.23+i*.71,4,hook=audit)
print('done')
