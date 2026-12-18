from temporal_cpu import *
import temporal_cpu as tc
dest=root/'plateau'
# Partition the six test cases by two groups per architecture.
part=int(sys.argv[3])
def load(name,sd):
    if name in ('base','short'):
        actor.blocks[0].mlp=copy.deepcopy(net.blocks[0].mlp)
        actor.load_state_dict(net.state_dict() if name=='base' else torch.load(root/'rl'/f'short{sd}.pt',map_location='cpu',weights_only=True)['actor'])
    elif name!='pcg':
        actor.blocks[0].mlp=block
        actor.load_state_dict(torch.load(folder/f'{name}{sd}.pt',map_location='cpu',weights_only=True))
def pcg(q,e):
    x=e.copy();A=q.H;D=A.diagonal()
    r=-A@x;z=r/D;p=z.copy();rho=r@z
    while True:
        if rho>1e-48:
            ap=A@p;a=rho/(p@ap);x+=a*p;r-=a*ap;z=r/D;nr=r@z;p=z+(nr/rho)*p;rho=nr
        yield x.copy()
def record(w,name,sd,i,hz,t,k,q,e,stepmm):
    g=q.H@e
    w.writerow([name,sd,i,hz,t,k,mm(e),.5*(e@g),np.linalg.norm(g)/np.sqrt(len(g)),stepmm])
@torch.no_grad()
def solve(w,name,sd,i,hz,t,q,e):
    st=(torch.from_numpy(e).view(1,-1,3),*q.start()[1:])
    old=e
    path=pcg(q,e)
    record(w,name,sd,i,hz,t,0,q,e,0.)
    for k in range(1,201):
        if name=='pcg':new=next(path)
        else:
            st=resetstep(q,st,k-1);new=st[0].numpy().ravel()
        if k in (1,3,5,10,12,20,30,40,50,60,75,100,125,150,175,200):
            record(w,name,sd,i,hz,t,k,q,new,mm(new-old))
        if k==50 and name!='pcg':
            restart=pcg(q,new)
            for j in range(1,51):
                x=next(restart)
                if j in (5,12,50):record(w,name+'+pcg',sd,i,hz,t,50+j,q,x,0.)
        old=new
    assert np.isfinite(new).all()
with torch.no_grad(),open(dest/(tag+'.csv'),'w') as f:
    w=csv.writer(f);w.writerow('name seed case hz frame k mm Q force step'.split())
    for i in test_ids[part::2]:
        for hz in (30,60):
            q=make(i,hz)
            states={}
            # Hold fixed both the cold frame and frame 4 of the same reference rollout.
            load('short',0)
            def keep(q,st,i,hz,t):
                if t in (0,3):states[t]=st[0].numpy().ravel().copy()
            run(i,hz,1.23+i*.71,4,hook=keep,carry_mamba_state=False)
            names=[mode]+dict(mlp=['short'],min=['base','pcg']).get(mode,[])
            for name in names:
                for sd in ([0] if name in ('pcg','base') else [0,1]):
                    load(name,sd)
                    for t,e in states.items():solve(w,name,sd,i,hz,t,q,e)
                    f.flush()
            print(i,hz,flush=True)
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
print('done')
