"""Shinka archive. The two coding agents write new operator families in network.py and edge.py."""
from shinka.database import Program,ProgramDatabase,DatabaseConfig
import sys,itertools,random,json,hashlib,contextlib,difflib,math
from pathlib import Path
import numpy as np
generation=int(sys.argv[2])
random.seed(275+generation)
np.random.seed(275+generation)
db=ProgramDatabase(DatabaseConfig(db_path='wide.sqlite',num_islands=1,archive_size=64,parent_selection_strategy='tournament',tournament_top_k=32,tournament_num_draws=3),embedding_model='')
def emit(spec,parent=None):
    cfg=dict(sorted(spec.items()))
    program="from network import WideGNN,Spec\n\ndef build():\n    return WideGNN(Spec(**"+repr(cfg)+"))\n"
    pid=hashlib.sha256(program.encode()).hexdigest()[:20]
    if pid in proposals or db.get(pid):return
    proposals[pid]=dict(id=pid,spec=cfg,program=program,parent=parent.id if parent else None,generation=generation)
def parent():
    with open('draws.log','a') as f,contextlib.redirect_stdout(f):
        p,_,_=db.sample(target_generation=generation)
    return p

def metrics(row):
    r=row['runs']
    lo=lambda k:min(v[k] for v in r)
    hi=lambda k:max(v[k] for v in r)
    failed=[]
    if row['params']<110000:failed.append('size')
    if max(hi('zero'),hi('cold_err'),hi('equiv'))>1e-8:failed.append('symmetry')
    if lo('cold_gain')<.02 or lo('warm')<.02 or hi('max_gain')>4 or hi('magnitude')>3:failed.append('scale')
    if min(lo('spatial'),lo('interaction'),lo('step'),lo('force'))<.005:failed.append('interaction')
    if lo('star')<1e-5:failed.append('cancellation')
    if lo('far')<1e-5:failed.append('reach')
    if generation and lo('pulse')<1e-6:failed.append('pulse')
    # A high perturbation magnitude by itself is NOT rewarded.
    score=min(v['pr'] for v in r)+min(v['entropy'] for v in r)/2
    return dict(score=score,failed=failed,pr=lo('pr'),entropy=lo('entropy'),star=lo('star'),far=lo('far'),
        max_gain=hi('max_gain'),force=lo('force'),step=lo('step'),spatial=lo('spatial'),response=lo('response'))
name='gen'+str(generation)
if sys.argv[1]=='add':
    rows=[json.loads(l) for l in open(name+'.jsonl')]
    assert len(rows)==len(json.load(open(name+'.json')))==len(set(r['id'] for r in rows))
    out=[]
    for row in sorted(rows,key=lambda r:r['id']):
        z=metrics(row)
        ok=not z['failed']
        src=row['program']
        old=db.get(row['parent']).code if row['parent'] else ''
        if not db.get(row['id']):
            db.add(Program(id=row['id'],generation=generation,island_idx=0,code=src,
             code_diff=''.join(difflib.unified_diff(old.splitlines(True),src.splitlines(True))),
             correct=ok,combined_score=z['score'] if ok else 0.,parent_id=row['parent'],
             metadata=dict(spec=row['spec'],edge_author='reviewer',network_author='root'),
             public_metrics=dict(params=row['params'],**{k:v for k,v in z.items() if k!='failed'}),text_feedback=str(z['failed'])))
        out.append({**row,**z})
    out.sort(key=lambda v:(bool(v['failed']),-v['score']))
    Path(name+'-results.json').write_text(json.dumps(out,indent=1))
    print(len(out),sum(not v['failed'] for v in out))
    for v in out[:5]: print(v['id'],v['params'],round(v['pr'],3),v['spec'])
else:
    proposals={}
    if generation==0:
        for (w,d,e),s,k,edge,H in itertools.product([(96,2,2),(96,4,1),(128,3,1),(112,2,2)],(True,False),
                                           ['gate','project','dot','plus','reflect'],[False,True],['bounded','raw','residual']):
            emit(dict(width=w,depth=d,expand=e,skip=s,graph='mix',edge=edge,head=H,nonlin=k,stem='signed'))
    else:
        from changes import change
        for i in range(15):
            p=parent()
            for s in change(p.metadata['spec'],i,generation):emit(s,p)
    print('generated',len(proposals))
    Path(name+'.json').write_text(json.dumps(list(proposals.values()),indent=1))
db.close()
