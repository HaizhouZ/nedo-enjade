from learn_diag import *
import json
torch.manual_seed(42)
def optims(m,lr):
    return [torch.optim.Muon([p for p in m.parameters() if p.ndim==2],lr=lr,adjust_lr_fn='original'),
            torch.optim.AdamW([p for p in m.parameters() if p.ndim!=2],lr=lr)]
def update(opts,m):
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    for opt in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)
def detach(st):return tuple(t.detach() for t in st)
@torch.no_grad()
def assess(m,q):
    st=q.start()
    out={}
    for k in range(1,51):
        st=q.step(st,m)
        if k in (1,10,20,30,50):
            out[f'mm{k}']=error(st[0])
            out[f'Q{k}']=q.energy(st[0])
    return out
def fit(mode,i,hz,iters):
    m=copy.deepcopy(net).train()
    q=Problem(Membrane(i),hz)
    opts=optims(m,1e-4)
    path=dest/f'{mode}_{i}_{hz}'
    with path.with_suffix('.jsonl').open('w') as f:
        def report(t):
            vals=dict(mode=mode,frame=i,hz=hz,corrections=t,updates=t if mode=='online' else t//10,**assess(m,q))
            print(json.dumps(vals,allow_nan=False),file=f,flush=True)
            print(i,mode,t,vals['mm30'],vals['mm50'],flush=True)
        report(0)
        for b in range(iters):
            if b%3==0:st=q.start()
            for j in range(10):
                post=q.step(st,m)
                if mode=='endpoint':
                    st=post
                else:
                    adj=post[0].detach().float() if mode=='position' else q.grad(post[0].detach())
                    post[2].backward(unit(adj)/(1 if mode=='online' else 10))
                    st=detach(post)
                    if mode=='online':update(opts,m)
            if mode=='endpoint':
                st[0].backward(unit(st[0].detach()))
                st=detach(st)
            if mode!='online':update(opts,m)
            if b+1 in (3,15,30,60,90,120,iters):report((b+1)*10)
    torch.save(m.state_dict(),path.with_suffix('.pt'))
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules

def imitate():
    m=copy.deepcopy(net).train()
    opts=optims(m,3e-4)
    samples=[]
    with torch.no_grad():
        for i in (0,16,26):
            obj=Membrane(i)
            for hz in (30,60,300):
                q=Problem(obj,hz)
                st=q.start()
                for k in range(41):
                    if k in (0,9,20,39):
                        g=q.grad(st[0]);target=-g/q.diag
                        samples.append((i,hz,k,q,g,st[1],st[2],target))
                    st=q.step(st,net)
    train=[x for x in samples if x[0]!=26]
    with open(dest/'imitate.jsonl','w') as f:
        for it in range(1201):
            if it in [0,120,360,600,1200]:
                with torch.no_grad():
                    for i,hz,k,q,g,p,s,t in samples:
                        d=q.direction(m,g,p,s)
                        print(json.dumps(dict(it=it,i=i,hz=hz,k=k+1,cos=cosine(d,t),holdout=i==26)),file=f)
                    f.flush()
            if it==1200:break
            i,hz,k,q,g,p,s,t=train[it%len(train)]
            d=q.direction(m,g,p,s)
            loss=(unit(d)-unit(t)).square().mean()
            loss.backward()
            update(opts,m)
    torch.save(m.state_dict(),dest/'imitate.pt')
    for i in [0,16,26]:
        obj=Membrane(i)
        for hz in (30,60,300):
            q=Problem(obj,hz)
            print('imitate',i,hz,assess(m,q)['mm50'],flush=True)
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
if __name__=='__main__':
    if sys.argv[2]=='imitate':imitate()
    else:fit(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]))
