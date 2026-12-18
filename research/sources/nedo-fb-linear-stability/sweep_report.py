from results import *
rows=[]
for arm in ('half','both'):
    d=P('jobs')/arm/'sweep'
    for path in sorted(d.glob('*.json')):
        data=[]
        for s in ('','seed7421','seed2511'):
            p=d/s/path.name
            ref=json.load(open(d.parent/'validation'/s/'500000.json'))
            def starts(ds):
                return {r['family']:tuple(r[k] for k in ['fingerprint','target_sha','clip','frame','hz']) for r in ds['records']}
            if not p.is_file():break
            v=json.load(p.open())
            assert v['seed']==ref['seed'] and starts(v)==starts(ref)
            data.extend(dict(r,seed=v['seed']) for r in v['records'] if r['valid'] and r['outer']==50)
        else:
            vt=next((r for r in data if r['seed']==7421 and r['family']=='human_vto'),None)
            rows.append(dict(arm=arm,step=int(path.stem),completed=len(data),
                             vto152=vt['force_rms_N'] if vt else None,
                             p50=pct([r['force_rms_N'] for r in data]),p90=pct([r['force_rms_N'] for r in data],.9),
                             max_excluding_vto152=max(r['force_rms_N'] for r in data if r is not vt)))
save('held_sweep.csv',rows)
for a in ('half','both'):
    print(a,[(r['step']//1000,round(r['vto152'],2) if r['vto152'] is not None else None,round(r['max_excluding_vto152'],3)) for r in rows if r['arm']==a])
