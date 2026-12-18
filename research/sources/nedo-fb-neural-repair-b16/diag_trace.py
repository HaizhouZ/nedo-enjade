"""Frozen checkpoint diagnostics, no parameter updates. Probe 60 common sphere starts."""
from diag_world import *
from training.nedo_fb.policy import local_units
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.soc import natural_increment
from training.enjade_matrix import apply_cloth_matrix_views
import os,csv,math
arm=CONFIG.backward
def rms(x):return x.square().sum(-1).mean().sqrt()
def peak(x):return x.square().sum(-1).max().sqrt()
def dot(x,y):return (x*y).sum()
def cosine(x,y):return dot(x,y)/(x.norm()*y.norm()).clamp_min(1.e-28)
def check(w,d):
    i,j=w.edges
    dif=d.index_select(1,i)-d.index_select(1,j)
    edge=(dif.square().sum(-1)/w.change_limit).max().sqrt()
    move=peak(d)/w.max_move_sq.sqrt().squeeze()
    return edge,move
def step(w,net,gamma,extra=False,score=True,reset=False):
    o=w.owners[0]
    op=w.local.contacts[o]
    be=w.backend
    n=w.n
    g=-w.force()
    a=w.hist.clone()
    if reset:a.zero_()
    q=local_units(w.context,torch.stack(w.contact_stiffness))
    def pred(grad,hist):
        return net(gradient=grad,q=q,history=hist,pinned=w.mask,graph=w.graph)
    d=pred(g,a)
    proposal=d*gamma
    e,m=check(w,proposal)
    def log(x):return torch.stack([t.reshape(()) for t in x]).detach()
    rec=dict(g=rms(g),gmax=peak(g),raw=rms(d),rawmax=peak(d),edge=e,move=m,prebulk=rms(op.free.r[:n]),precontact=rms(g-op.free.r[:n]),cg=cosine(g,d),preforce=rms(op.rhs[:n]),prelambda=rms(op.free.r[:n]+op.rhs[:n]))
    if extra:
        for key,h in (('cold',torch.zeros_like(a)),('no_s',torch.cat((a[...,:3],torch.zeros_like(g)),-1)),('no_g',torch.cat((torch.zeros_like(g),a[...,3:]),-1))):
            u=pred(g,h)
            rec[key]=rms(u)
            rec[key+'_ratio']=torch.maximum(*check(w,u))
        for key,ag in (('bulk',op.free.r[:n][None]),('lambda',-op.rhs[:n][None])):
            u=pred(ag,a)
            rec[key+'_ratio']=torch.maximum(*check(w,u))
            rec[key+'_proposal']=rms(u)
        rec['histg']=rms(a[...,:3]);rec['hists']=rms(a[...,3:])
        rec['qmax']=q[...,2].amax()
    ok=(e<=1)&(m<=1)&w.valid(g).all()
    full=torch.zeros_like(be.trials[0])[None]
    full[:,:n].copy_(torch.where(ok,proposal,0.))
    if score:
        valid=w.local.training_quadratic(w,full)
        ok=ok&valid.all()
        linear=w.local.frozen[o][1]
        ad=apply_cloth_matrix_views(w.local.views[o],torch.nn.functional.pad(d[0],(0,0,0,full.size(1)-n)),w.local.frozen[o][2])[:n]
        rec['gtd']=dot(g,d)
        rec['dtad']=dot(d,ad)
        rec['quad_star']=-rec['gtd']/rec['dtad'].clamp_min(1.e-30)
        rec['unmasked_quad']=rec['gtd']+.5*rec['dtad']
        rec['unmasked_rad']=rec['gtd']+rec['dtad']
        rec['assembly']=valid.float().sum()
    x0=be.trials[0][:n].clone()
    be.load_proposal(full,ok.reshape(1))
    w.local.recover(full)
    be.advance(w.stage)
    w.local.refresh(w.owners,2)
    post=w.force()
    ok=ok&w.valid(post).all()
    x1=be.trials[0][:n]
    s=(x1-x0)[None]
    rec.update(moved=rms(s),move_error=rms(s-full[:,:n]),force=rms(op.rhs[:n]),net=op.rhs[:n].sum(0).norm(),postg=rms(post),bulk=rms(op.free.r[:n]),dual=rms(op.rhs[:n]+op.free.r[:n]),condcontact=rms(post+op.free.r[:n]),maxpost=peak(post),ok=ok.float())
    if score:
        merit,seed,balance,normal,tan,r,_=w.local.score(w,post)
        rec.update(total=merit[0],quad=balance[0],soc=normal[0]+tan[0],quad_rad=dot(d,linear),soc_rad=dot(d,op.g[:n]),rad=dot(seed,d),grad=seed.norm())
    else:
        op.apply(op.g,op.eq_seed,3)
        rec.update(soc=op.metric.sum())
    w.hist.copy_(net.commit(a,g,s,ok.reshape(1),w.mask))
    return rec,log(rec.values())
def make_replay(fn):
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    cg=torch.cuda.CUDAGraph()
    with fb.gpu._suspend_capture_gc(),torch.cuda.graph(cg,stream=stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):
        rec,out=fn()
    def play():
        cg.replay()
        return dict(zip(rec,out.tolist()))
    play.cg=cg
    return play
def sources():
    s=np.load('../../cloud/neural/base/starts.npz')
    return dict(zip(s['frames'],s['q'])),s['initial']
@torch.no_grad()
def main():
    src,ini=sources()
    tag=lambda k:f'{arm}/run/weights_{k:06d}.pt'
    keys=[int(k) for k in sys.argv[1:]]
    assert keys
    w,probe,net=build(tag(keys[0]),src)
    w.gain=torch.ones((),device='cuda')
    def init(k):
        probe.prepare(k)
        w.prepare([0],[0])
    for j in range(2):
        init(605)
        step(w,net,w.gain,True)
        w.warm+=1
    f1=make_replay(lambda:step(w,net,w.gain,False))
    f2=make_replay(lambda:step(w,net,w.gain,True))
    rows=[]
    for k in keys:
        rows=[]
        net.load_state_dict(torch.load(tag(k),map_location='cpu',weights_only=True)['network'])
        path=Path(f'{arm}/sphere/weights_{k:06d}.csv')
        original={(int(a['frame']),int(a['outer'])):a for a in csv.DictReader(path.open())} if path.exists() else {}
        for index,fr in enumerate(range(605,1201,10)):
            init(fr)
            assert np.max(np.abs(w.backend.trials[0][:w.n].cpu().numpy()-ini[index]))<1e-6
            a=f1()
            b=f2() if a['ok'] else {}
            ref=original.get((fr,1),dict(valid=str(bool(a['ok'])),force_rms_N=None,step_m=None))
            row=dict(arm=arm,ck=k,frame=fr,valid=int(ref['valid']=='True'),ref_rms=float(ref['force_rms_N'] or 'nan'),ref_step=float(ref['step_m'] or 'nan'),**{'a_'+key:v for key,v in a.items()},**{'b_'+key:v for key,v in b.items()})
            rows.append(row)
        Path('diagnosis').mkdir(exist_ok=True)
        save(f'diagnosis/{arm}_{k:06d}_trace.csv',sorted(rows,key=lambda r:-len(r)))
        current=rows[-60:]
        print(arm,k,'valid vs reference',sum(r['a_ok']!=r['valid'] for r in current),'valid second',sum(r.get('b_ok',0) for r in current),flush=True)
        active=[r for r in current if r['a_ok']]
        if not active:continue
        for p in ('a_','b_'):
            q=lambda key:np.array([z[p+key] for z in active])
            good=(q('gtd')<0)&(q('dtad')>0)
            ratio=-q('dtad')[good]/q('gtd')[good]
            print(arm,k,p,"pos curvature and descent",int(good.sum()),"med scale vs best, k, gain mm/N, g, step mm, limit",*[float('%.5g'%np.median(x)) for x in (ratio,q('dtad')/13005/q('raw')**2,1000*q('raw')/q('g'),q('g'),1000*q('raw'),np.maximum(q('edge'),q('move')))],flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
