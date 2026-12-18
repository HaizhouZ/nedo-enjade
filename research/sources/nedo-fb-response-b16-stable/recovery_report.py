from results import root,read,write,names
from compare import held
import numpy as np
def analyze(tag):
    dest=root/'recovery'/tag
    result={}
    old=held('old')[0]
    samples=[]
    for seed in (317,7421,2511):
        path=dest/f'holdout_{seed}.json'
        if not path.is_file():return {}
        data=read(path)['records']
        assert all(old[seed,x['family']]==tuple(x[k] for k in ('clip','frame','fingerprint','target_sha','hz')) for x in data)
        samples+=data
    for task in ('held','fixed','fixed_ls','long','long_ls'):
        if task=='held':
            rows=samples
            n=27
            retries=sum(bool(x.get('restart')) for x in rows)
        else:
            path=dest/f'{task}.json'
            if not path.is_file():continue
            rows=read(path)['records']
            retries=rows[-1]['restarts_total']
            n=600 if task.startswith('long') else 60
            if task.startswith('fixed'):
                assert {x['frame'] for x in rows}==set(range(605,1200,10))
                assert max(x['max_init_error_m'] for x in rows)<1.e-6
        valid=[x for x in rows if x['valid'] and x['outer']==(50 if task=='held' else 15)]
        a=dict(complete=len(valid),total=n,used_restart=retries)
        if len(valid)==600:a['angle_deg']=valid[-1]['angle_deg']
        for k in names:a[k]=np.percentile([x[k] for x in valid],[50,90]).tolist() if valid else []
        result[task]=a
    write(dest/'summary.json',result)
    return result
if __name__=='__main__':
    report=['# 额外启用一次几何重试','','每轮计算原始和冷启动两份提议。只有原提议违反几何保护时，才改用第二份。物理轮数不变。误差列为合格项的中位数 / P90。','',
            '| 权重 | 测试 | 完成 | 采用重试次数 | 力残差 N | 净力 N | SOC-FB J | 跟转 ° |','|---|---|---:|---:|---:|---:|---:|---:|']
    for tag in ('bounded','500000'):
        z=analyze(tag)
        for key,desc in [('held','留出 50 轮'),('fixed','固定旋转球'),('fixed_ls','固定旋转球开线搜索'),('long','连续 600 帧'),('long_ls','连续 600 帧开线搜索')]:
            if key not in z:continue
            a=z[key]
            report.append('| '+' | '.join([tag,desc,f"{a['complete']}/{a['total']}",str(a['used_restart']),
                *[' / '.join(f'{v:.4g}' for v in a[k]) or '—' for k in names],
                f"{a['angle_deg']:.2f}" if 'angle_deg' in a else '—'])+' |')
    (root/'recovery.md').write_text('\n'.join(report)+'\n')
