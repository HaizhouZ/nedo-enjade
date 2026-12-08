"""NeDO appendix A. A budget is fixed until the instance resets."""
def horizons(step):
    level = min(7,step//5000)
    return tuple(1 << i for i in range(max(0,level-5),level+1))

def initialize(sample, step, rng):
    sample.budget = rng.choice((10,20,30))
    sample.horizon = rng.choice(horizons(step))
    sample.remaining = sample.budget
    sample.recorded_window_length = 1
    sample.start_frame = sample.check["frame"]

def before_chunk(batch, sampler, stage, step, fresh):
    due = [] if fresh else [s for s in batch if s.remaining==0]
    if due:
        sampler.reseed(due,stage,window=128,continuous=True)
    for s in (batch if fresh else due):
        if fresh or not s.check.get('continued',False):
            initialize(s,step,sampler.rng)
        else:
            assert s.check['frame']==s.start_frame+s.recorded_window_length-1
            s.remaining=s.budget
    for s in batch:
        s.new_frame = s.remaining==s.budget
    return len(due) if not fresh else len(batch)

def advance(batch,metrics,count):
    counters={}
    for k in (10,20,30):
        counters[f'rollout/budget_{k}']=sum(s.budget==k for s in batch)
        counters[f'rollout/committed_{k}']=sum(s.budget==k and ok for s,ok in zip(batch,metrics['committed']))
    counters['rollout/target_max']=max(s.horizon for s in batch)
    counters['rollout/frame_max']=max(s.recorded_window_length for s in batch)
    counters['rollout/new_instances']=sum(s.new_frame and not s.check.get('continued',False) for s in batch)
    counters['rollout/frames_due']=sum(s.remaining<=count for s in batch)
    counters['rollout/invalid']=sum(not v for v in metrics['good_chunks'])
    for s,ok in zip(batch,metrics['good_chunks']):
        s.remaining=max(0,s.remaining-count) if ok else 0
    return counters
