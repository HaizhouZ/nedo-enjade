"""Shinka parent sample from the stress-tested survivors, not the raw archive."""
from agent_search import db,ProgramDatabase,DatabaseConfig,Path,hashlib,json
import csv,contextlib
from dataclasses import replace
# Load only unique originals into the second Shinka archive to avoid mixing scores.
safe=ProgramDatabase(DatabaseConfig(db_path='stress.sqlite',num_islands=1,archive_size=32,parent_selection_strategy='tournament',tournament_top_k=12,tournament_num_draws=2),embedding_model='')
for r in csv.DictReader(open('prior.csv')):
    if r['admitted']=='True':
        a=db.get(r['id'])
        if not safe.get(a.id):safe.add(replace(a,parent_id=None,combined_score=float(r['weakest']),generation=0))
pool={}
with open('epoch4_tournaments.log','w') as f,contextlib.redirect_stdout(f):
    for _ in range(50):
        p,_,_=safe.sample(target_generation=1)
        s=p.metadata['spec']
        if s['aggregate']=='symmetric' and s['readout']=='local2':
            pool.setdefault((s['unit'],s['swap']),p)
folder=Path('epoch4')
folder.mkdir(exist_ok=True)
for k,p in pool.items():
    print(k,p.id)
    for share in ('source','receiver','symmetric','diagonal_plus_cross','full'):
        for power in (1,0.5,0.25):
            if share=='full' and power==1:continue
            spec=dict(p.metadata['spec'],share=share,power=power)
            code=p.code.split('SPEC =')[0]+Path('tying.txt').read_text().replace('__SPEC__',repr(dict(sorted(spec.items()))))
            pid=hashlib.sha256(code.encode()).hexdigest()[:20]
            (folder/f'{pid}.py').write_text(code)
            (folder/f'{pid}.json').write_text(json.dumps(dict(generation=4,spec=spec,author='root',parent=p.id,
             edit='test tying poorly excited directed edge channels and soften the material simplex, keeping the physical stiffness unchanged'),indent=2))
db.close()
safe.close()
