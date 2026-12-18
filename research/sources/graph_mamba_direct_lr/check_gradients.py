"""Report paired tests. The frozen objective is only compared within one fixed pre-state."""
import json
from pathlib import Path
def read(path):
    return [json.loads(row) for row in Path(path).read_text().splitlines()]
result={}
for t in (20000,30000,50000):
    samples=read(f'trial_gradient_{t}.jsonl')
    assert len({(s['family'],s['outer']) for s in samples})==24
    counts=dict(current_loss_down=0,current_force_up=0,current_both_up_and_loss_down=0,final_force_up=0,final_both_up_and_current_loss_down=0)
    for s in samples:
        r=s['rows']
        assert all(len(z)==16-s['outer'] and all(x['ok'] for x in z) for z in r.values())
        a,b,c=r['1.0'],r['0.0'],r['repeat']
        down=a[0]['q']<min(b[0]['q'],c[0]['q'])
        def up(i,k):return a[i][k]>max(b[i][k],c[i][k])
        counts['current_loss_down']+=down
        counts['current_force_up']+=up(0,'force')
        counts['current_both_up_and_loss_down']+=down and up(0,'force') and up(0,'soc')
        counts['final_force_up']+=up(-1,'force')
        counts['final_both_up_and_current_loss_down']+=down and up(-1,'force') and up(-1,'soc')
    result[t]=counts
print(json.dumps(result,indent=2))
Path('gradient_counts.json').write_text(json.dumps(result,indent=2))
