"""Official cubic objective with separate solver trial and DAT anchor."""
import inspect
import torch
from nedo.collision import DAT
from nedo.train import pool, batch
from nedo.state import ContactSnapshot

stats=dict(projected=0,refreshed=0,commits=0)
trace=[]
dat_cache={}

def projector(e):
    key=(e.sequence.garment,e.solver.has_pins)
    if key not in dat_cache:
        c=e.solver.config
        dat_cache[key]=DAT(e.solver.model,query_radius=c.query_radius,gamma=c.dat_gamma)
    return dat_cache[key]

@torch.no_grad()
def advance(group,targets):
    if not group:return
    results=[projector(e).project(e.state.collision_snapshot,x.detach(),e.anchor) for e,x in zip(group,targets)]
    flags=torch.cat([r.needs_refresh for r in results]).tolist()
    changed=[]
    for e,r,refresh in zip(group,results,flags):
        e.anchor=r.positions
        if refresh:changed.append(e)
    if changed:
        pairs=batch.detect_batch([e.solver.detector for e in changed],[e.anchor for e in changed],changed[0].solver.config.query_radius)
        for e,p in zip(changed,pairs):
            e.state.collision_snapshot=ContactSnapshot(e.anchor,p)
            batch.cache_episode_trajectory(e)
    stats['projected']+=len(group)
    stats['refreshed']+=len(changed)

def accept(episodes,completed,step):
    group=[episodes[i] for i,_ in completed]
    xs=[r.positions for _,r in completed]
    advance(group,xs)
    if step%100==0 or step==1:
        trace.append(torch.stack([(e.anchor-x.detach()).square().sum(1).max() for e,x in zip(group,xs)]).max().sqrt())
    for e in group:
        if e.state.iteration+1==e.solver.config.iterations:stats['commits']+=1

def metrics():
    gap=float(trace.pop()) if trace else None
    out=dict(stats,anchor_trial_max_m=gap)
    stats.update(projected=0,refreshed=0,commits=0)
    return out

def install():
    # Detect from the frame start, then move anchor towards the inertial predictor.
    src=inspect.getsource(batch.prepare_batch)
    assert src.count('reference = target.clone()')==1
    src=src.replace('reference = target.clone()', 'reference = positions.clone()')
    src+='\n            episode.anchor = state.positions\n        advance(group,[e.state.candidate for e in group])\n'
    ns=dict(vars(batch),advance=advance)
    exec(src,ns)
    pool.prepare_batch=ns['prepare_batch']
    src=inspect.getsource(pool.EpisodePool.accept_many)
    import textwrap
    src=textwrap.dedent(src).replace('    ready = []','    accept( self.episodes, completed, step)\n    ready = []')
    assert src.count('            ready.append(index)')==1
    src=src.replace('            ready.append(index)','            episode.state.candidate = episode.anchor\n            ready.append(index)')
    ns=dict(vars(pool),accept=accept)
    exec(src,ns)
    pool.EpisodePool.accept_many=ns['accept_many']
    original=pool.EpisodePool.checkpoint
    def checkpoint(self):
        payload=original(self)
        payload['cubic_dual']=[(e.anchor.cpu(),e.state.collision_snapshot.reference.cpu()) for e in self.episodes]
        return payload
    pool.EpisodePool.checkpoint=checkpoint
    init=pool.EpisodePool.__init__
    def restore(self,*args,saved=None,**kw):
        init(self,*args,saved=saved,**kw)
        if saved:
            for e,(anchor,ref) in zip(self.episodes,saved['cubic_dual'],strict=True):
                e.anchor=anchor.to(self.device)
                e.state.collision_snapshot=e.solver.detect(ref.to(self.device))
                batch.cache_episode_trajectory(e)
    pool.EpisodePool.__init__=restore
