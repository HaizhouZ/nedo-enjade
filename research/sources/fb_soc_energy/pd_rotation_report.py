"""Metrics on the common settled five-layer sphere benchmark at final trial per frame."""
import csv
import sys
from pathlib import Path

import numpy as np

out = Path('primal_dual_500k')
sources = {
    'PD500': out / 'fbpd500_settled.npz',
    'FB500': Path('../contact3/rollout/fb15_settled.npz'),
    'SOC energy 500k': Path('linear500k/fbclip_settled.npz'),
    'PCG5x8': Path('rollout/PCG5x8_settled.npz'),
    'PCG5x100': Path('../contact3/rollout/PCG5x100_settled.npz'),
}
def measures(name, path, seed):
    with np.load(path) as data:
        np.testing.assert_array_equal(data['q'][599], seed)
        end = len(data['stats']) - int(str(data['error']) != 'null')
        positions = data['trial'][599:end].reshape(-1,5,2601,3)
        positions[0] = seed.reshape(5,2601,3)
        z = positions[...,0].astype(np.float64) + 1j * positions[...,1]
        angle = np.rad2deg(np.unwrap(np.angle((z * z[:1].conj()).sum(-1)),axis=0)).mean(1)
        assert np.isfinite(angle).all()
        metrics = data['metrics'][600:end,-1,0].astype(np.float64)
    for first, last in [(601,1200),(1201,1800)]:
        last = min(last,end)
        if first > last:
            continue
        rows = metrics[first-601:last-600]
        load, work_limit, power = rows[:,1].sum(), 0.6*rows[:,5].sum(), rows[:,9].sum()
        yield dict(model=name, first=first, last=last, angle_deg=angle[last-600],
                   load_N=load/len(rows), slip_m_s=rows[:,5].sum()/load,
                   contact_mean_slip_m_s=rows[:,3].sum()/rows[:,0].sum(),
                   mean_gap_W=(work_limit+power)/len(rows),
                   signed_gap_pct=100*(work_limit+power)/work_limit)
if __name__ == '__main__':
    seed = np.load('rollout/settled.npz')['q'][:13005]
    rows = []
    for name,path in sources.items():
        if name=='PD500' and '--references' in sys.argv:
            continue
        rows.extend(measures(name,path,seed))
    writer=csv.DictWriter(sys.stdout,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
