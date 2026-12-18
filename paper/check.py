"""Check manuscript numbers against the tracked, frame-level evidence."""
from analyze import read, grouped, tags, frames
import numpy as np


def close(x, expected, tol):
    np.testing.assert_allclose(x, expected, rtol=0, atol=tol)


def check_response():
    rows = grouped(read('data/response.csv'), ['id', 'frame', 'step', 'factor'])
    assert len(rows) == 2880
    counts = []
    centers = []
    for c in [1.01, 1.005, 1.02]:
        measures = []
        for tag in tags:
            for j in [2, 5, 15]:
                def arm(factor):
                    return np.array([[float(rows[tag, str(f), str(j), str(factor)][key])
                                     for key in ['log_norm', 'direction', 'scale']] for f in frames])
                a = (arm(c) - arm(1/c)) / (2*np.log(c))
                close(a[:, 0], a[:, 1]+a[:, 2], 1e-12)
                measures.append(a)
                if c == 1.01:
                    counts.append([sum(abs(arm(k)[:,1]) > abs(arm(k)[:,2])) for k in [.5, 2.]])
        centers.append(np.median(measures, axis=1)[:,0])
        x = np.concatenate(measures)
        assert (x[:,0]<0).all() and sum(abs(x[:,1])>abs(x[:,2])) == 354
    assert np.max(abs(np.array(centers)-centers[0])) < .00017
    assert counts == [[59,59],[41,60],[14,60],[60,60],[44,60],[18,60]]


def check_replay():
    r = grouped(read('data/replay.csv'), ['id','frame','arm','updates'])
    assert len(r) == 11520
    for v in tags:
        def g(m):
            a = np.array([[float(r[v,str(f),m,str(k)]['grad_norm']) for k in range(16)]
                          for f in frames])
            assert np.isfinite(a).all() and (a>0).all()
            return a
        for t in read('data/end15.csv'):
            if t['ver'] == v:
                a = g(t['mode'])[:,15]
                b = g('replay')[:,15]
                close([np.median(a),np.quantile(a.astype(np.float32),np.float32(.9)),np.median(a/b),sum(a>b)],
                      [float(t[k]) for k in ['g15_med','g15_p90','g15_paired_median_factor','n_worse']], 1e-6)
        ratio = g('within')[:,15]/g('replay')[:,15]
        assert np.all(np.median(ratio.reshape(6,10), axis=1)>1)
        assert sum(ratio>10) == {'05':11, '08':15}[v]
        cross = ratio*g('replay')[:,15]**2/(g('direction')[:,15]*g('scale')[:,15])
        assert sum(cross>1) == {'05':37, '08':48}[v]
        for mode, values in [('control',[309.,313.3]),('within',[257.5,202.7])]:
            a = [float(t['angle']) for t in read('data/spin.csv') if t['id']==v and t['arm']==mode]
            assert len(a)==3
            close(np.median(a),values[tags.index(v)],.05)


def check_controls():
    heads = grouped(read('data/heads.csv'), ['heads'])
    for key, values in dict(FF=[22.79,112.08,8], FC=[25.45,31.49,1], CF=[21.96,177.17,9],
                            CC=[21.86,26.31,1], FCearly=[24.13,28.78,1], FClate=[22.34,39.01,3]).items():
        close([float(heads[key,][k]) for k in ['R15','P90_R15','above100_R15']],values,.005)
    data = grouped(read('data/rules.csv'), ['model','rule'])
    for model, values in [('05',[.114,.364,.148,.599,.139,.688]),
                          ('08',[.109,.331,.171,.582,.178,.673]),
                          ('fb',[.104,.383,.127,.510,.139,.581])]:
        close([float(data[model,rule][key]) for rule in ['Jacobi','JacobiHB','graphJac']
               for key in ['fixed','oracle']],values,.0005)


if __name__ == '__main__':
    check_response()
    check_replay()
    check_controls()
    print('Verified local responses, replay endpoints, spin medians, controller swaps and rule fits.')
