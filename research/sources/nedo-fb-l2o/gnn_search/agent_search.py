"""Agent edits are local code in mutations/. ShinkaEvolve owns the archive,
fitness tournament and parent selection. No API model, checkpoint or training."""
from pathlib import Path
import os, sys, json, random, hashlib, contextlib, difflib, collections
import numpy as np
from shinka.database import Program,ProgramDatabase,DatabaseConfig
from space import signature

random.seed(173)
np.random.seed(173)
db=ProgramDatabase(DatabaseConfig(db_path='programs.sqlite',num_islands=1,archive_size=48,
        parent_selection_strategy='tournament',tournament_top_k=16,tournament_num_draws=3),
        embedding_model='')
def rows(name):
    return [json.loads(l) for split in ['local','remote'] for l in Path(f'{name}-{split}.jsonl').read_text().splitlines()]
def emit(gen,spec,parent=None,edit='',writer='root'):
    folder=Path(f'epoch{gen}')
    folder.mkdir(exist_ok=True)
    body=Path('mutations',spec['unit']+'.py').read_text()
    code=body+Path('template.txt').read_text().replace('__SPEC__',repr(dict(sorted(spec.items()))))
    pid=hashlib.sha256(code.encode()).hexdigest()[:20]
    if any(Path(f'epoch{i}/{pid}.py').exists() for i in range(gen+1)):return
    (folder/f'{pid}.py').write_text(code)
    record=dict(generation=gen,spec=spec,author=writer,parent=parent.id if parent else None,edit=edit)
    (folder/f'{pid}.json').write_text(json.dumps(record,indent=2))
def ingest(gen):
    name=f'epoch{gen}'
    metrics=rows(name)
    assert len(metrics)==len(list(Path(name).glob('*.py')))==len({v['id'] for v in metrics})
    for dt in sorted(metrics,key=lambda r:r['id']):
        pid=dt['id']
        row=json.loads(Path(name,f'{pid}.json').read_text())
        src=Path(name,f'{pid}.py').read_text()
        assert hashlib.sha256(src.encode()).hexdigest()[:20]==pid
        if db.get(pid):continue
        diff=''
        if row['parent']:
            old=db.get(row['parent']).code
            diff=''.join(difflib.unified_diff(old.splitlines(True),src.splitlines(True)))
        db.add(Program(id=pid,code=src,parent_id=row['parent'],island_idx=0,
                 generation=gen,correct=dt['correct'],combined_score=dt['score'],
                 public_metrics={k:v for k,v in dt.items() if type(v) in (float,int)},
                 metadata=row,code_diff=diff,text_feedback=str(dt['failed'])))
    print('ingested',len(metrics),'survivors',sum(d['correct'] for d in metrics))
    for d in sorted(metrics,key=lambda r:-r['score'])[:4]:print(d['id'],signature(d['spec']),d['score'],d['rel_min'])
def parent(gen):
    with open(f'epoch{gen}_tournaments.log','a') as f,contextlib.redirect_stdout(f):
        a,_,_=db.sample(target_generation=gen)
    return a

def initial():
    old=rows('first')
    for record in old:
        if record['violations']:continue
        spec=record['spec']
        emit(0,spec,edit='initial survivor of the symbolic screen')
        emit(0,dict(spec,encoding='balanced'),edit='split the physical scale before and after graph messages')
def descendants():
    # Each drawn parent competes with at least one operator-level edit by each agent.
    for _ in range(12):
        p=parent(1)
        spec=p.metadata['spec']
        for u in ['root1','root2','review1','review2']:
            for style in [spec['aggregate'],'balanced_mean']:
                for ctx in [spec['context'],'constant']:
                    emit(1,dict(spec,aggregate=style,context=ctx,unit=u),p,
                          'smooth nonzero-pair activation and vary aggregation or material visibility',
                          'reviewer' if u.startswith('review') else 'root')
if __name__=='__main__':
    if sys.argv[1]=='initial':initial()
    elif sys.argv[1]=='add':ingest(int(sys.argv[2]))
    elif sys.argv[1]=='mutate':descendants()
    db.close()
