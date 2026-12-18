from agent_search import db,parent
from pathlib import Path
import hashlib,json
folder=Path('epoch3')
folder.mkdir(exist_ok=True)
# The constant history directions failed when the observations coincided.
# Let nonlinear vector features with a shared current input travel different paths.
parents={}
for i in range(96):
    p=parent(3)
    s=p.metadata['spec']
    if s['history']=='both' and s['context']=='material' and s['unit'] in ('root3','review3','review1','root1','review2','root2','max'):
        parents.setdefault(s['unit'],p)
for unit,p in parents.items():
    print(unit,p.id)
    for style in ['symmetric','balanced_mean']:
        for route in ['power','cheb','diff','local2']:
            for swap in [False,True]:
                s=dict(p.metadata['spec'],aggregate=style,readout=route,swap=swap)
                code=p.code.split('SPEC =')[0]+Path('routing.txt').read_text().replace('__SPEC__',repr(dict(sorted(s.items()))))
                pid=hashlib.sha256(code.encode()).hexdigest()[:20]
                (folder/f'{pid}.py').write_text(code)
                (folder/f'{pid}.json').write_text(json.dumps(dict(generation=3,spec=s,author='root',parent=p.id,
                edit='Move temporal channels to different message depths, retain current input on both, learn source and receiver coupling directly.'),indent=2))
db.close()
