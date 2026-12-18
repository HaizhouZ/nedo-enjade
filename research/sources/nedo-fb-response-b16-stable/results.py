"""Regenerate paired metrics, the fixed-benchmark table and time-series plots."""
from pathlib import Path
import sys,csv,datetime as dt,json,statistics
import numpy as np
from compare import root,run,compare,fixed,names
from audit_progress import readlog
def read(f):return json.loads(f.read_text())
def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)
def obs(tag,kind):
    base=root/('accepted_scale' if kind=='feedback' else 'matched')/tag
    f=base/('long.json' if kind=='none' else 'long_ls.json')
    if not f.exists():return []
    data=read(f)
    r=[x for x in data['records'] if x['valid']]
    assert data['complete']==len(r) and [x['frame'] for x in r]==list(range(601,601+len(r)))
    return r
def feedback(tag):
    f=root/'accepted_scale'/tag/'fixed_ls.json'
    if not f.is_file():return
    a=read(f)['records']
    assert {x['frame'] for x in a}==set(range(605,1201,10))
    assert max(x['max_init_error_m'] for x in a)<1e-6
    return {(x['frame'],x['outer']):x for x in a if x['valid']}
def analysis(tag):
    a=run(tag)
    if feedback(tag) is not None:
        a['fixed15_feedback']=compare(feedback('old'),feedback(tag),15)
    v=obs(tag,'feedback')
    if v:a['long_feedback']=dict(n=len(v),angle=v[-1]['angle_deg'],**{k:np.percentile([x[k] for x in v],[50,90]).tolist() for k in names})
    f=root/'gradients'/f'{tag}.json'
    if f.is_file():a['gradients']=read(f)
    f=root/'comparisons'/f'{tag}.json'
    write(f,a)
    return a
def performance(rows):
    start=dt.datetime.strptime((root/'log').open().readline().strip(),'%a %b %d %I:%M:%S %p UTC %Y').replace(tzinfo=dt.timezone.utc)
    duration=(root/'run/train.jsonl').stat().st_mtime-start.timestamp()
    k=rows[-1]['step']
    weight=np.diff([0]+[x['step'] for x in rows])
    assert min(weight)>0
    def avg(name):return np.average([r[name] for r in rows],weights=weight)
    out=dict(step=k,elapsed_s=duration,wall_updates_per_s=k/duration,wall_examples_per_s=16*k/duration,
             skips=sum(r['skipped_updates'] for r in rows),max_used_gpu_GiB=max(r['memory_gib'] for r in rows),max_param_norm=max(r['parameter_norm'] for r in rows),
             max_grad_norm=max(r['grad_norm'] for r in rows),merit_gt_1e6=sum(r['merit_gt_1e6'] for r in rows),
             geometry_rejections=sum(r['geometry_failed'] for r in rows),rejected_with_signal=sum(r['reject_seed_nonzero'] for r in rows),
             **{t:avg(t) for t in ('accepted_fraction','backprop_fraction','direction_low_fraction','scale_low_fraction','scale_at_floor','dir_projection_rate','scale_projection_rate')})
    out['scene']={}
    for key in sorted(set(r['source'] for r in rows)):
        a=[(x,n) for x,n in zip(rows,weight) if x['source']==key]
        steps=sum(n for _,n in a)
        out['scene'][key]=dict(steps=int(steps),updates_per_s=steps/sum(n/x['steps_per_s'] for x,n in a),median_vertices=float(np.median([x['vertices'] for x,_ in a])))
    return out
def table(allvalues):
    def pair(x):
        return ' / '.join(f'{v:.4g}' for v in x) if x else '—'
    rows=['# 双头固定起点与连续仿真','',
        'old 是修复前训练的旧 50 万步权重。calibrated 只对它使用新输入和冷启动校准。bounded 为在 calibrated 上启用有界激活校准的旧权重。数字标签为本次从头训练的步数。', '',
        'unit 限制方向输出在 ±1，bounded100 恢复原始初始尺度，separate 分开归一化两次梯度，current 只保护当前梯度。', '',
        '数值列为中位数 / P90。部分完成的存档只统计完成的样本，不能据此判断优于全通过的存档。配对结果、改善数及旧权重在相同子集上的数值保存在 [comparisons](comparisons)。','',
        '## 固定起点','',
        '| 权重 | 测试 | 完成 | 力残差 N | 净力 N | SOC-FB J |','|---|---|---:|---:|---:|---:|']
    labels=[('held50','留出 50 轮'),('fixed15','旋转球 15 轮'),('fixed15_ls','旋转球 15 轮，原线搜索'),('fixed15_feedback','旋转球 15 轮，线搜索实际尺度')]
    for tag,a in allvalues.items():
        for name,text in labels:
            p=a.get(name)
            if p is None:continue
            rows.append('| '+ ' | '.join([tag,text,f"{p['n_new']}/{p['n_old']}",*[pair(p[k].get('all_valid')) for k in names]])+' |')
    rows+=['','## 连续 600 帧，每帧 15 轮','','| 权重 | 模式 | 完成帧 | 跟转角 ° | 力残差 N | 净力 N | SOC-FB J |','|---|---|---:|---:|---:|---:|---:|']
    for tag,a in allvalues.items():
        for name,text in [('long','关闭线搜索'),('long_ls','原线搜索'),('long_feedback','线搜索实际尺度')]:
            p=a.get(name)
            if p is None:continue
            angle=f"{p['angle']:.2f}" if p['n']==600 else '未完成'
            rows.append('| '+' | '.join([tag,text,str(p['n']),angle,*[pair(p.get(k)) for k in names]])+' |')
    rows+=['','## 力翻倍与两头反传','','方向导数按最大力分量统计。尺度梯度为尺度头末层线性输出的反传梯度范数。响应为冻结全局分母时的直接路径。','',
           '| 权重 | 无响应 / 360 | 局部响应中位数 μm，网格 / 平面 | 远场保留比例，网格 / 平面 | 方向导数 < 0.02 | 尺度梯度 < 1e−4 | 有效反传轮数 |','|---|---:|---:|---:|---:|---:|---:|']
    for tag,a in allvalues.items():
        if 'response' not in a:continue
        g=a.get('gradients',{}).get('all',{})
        v=list(a['response'].values())
        rows.append('| '+' | '.join([tag,str(sum(x['fixed_zero'] for x in v)),pair([x['fixed_median_um'] for x in v]),pair([x['retention'] for x in v]),*[str(g.get(k,'—')) for k in ('small_peak','scale_low','n')]])+' |')
    rows+=['','[测试设计与指标定义](../README.md)','']
    (root/'results.md').write_text('\n'.join(rows))
def plot(tags,rows,focus):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#acb4c2','font.size':10})
    colors=['#687287','#006d70','#cc6418']
    def kind(ax):
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dee3e8',lw=.7)
    fig,ax=plt.subplots(2,2,figsize=(12.8,7.7),layout='constrained')
    fig.suptitle('NeDO 双头训练   |   固定起点验证与梯度监控',fontsize=17)
    times=[int(k)/10000 for k in tags if k!='old']
    a=[p for k,p in tags.items() if k!='old']
    for i,(key,title) in enumerate([('held50','留出集 50 轮'),('fixed15','旋转球 15 轮')]):
        ax[0,0].plot(times,[p[key]['n_new']*100/p[key]['n_old'] for p in a],marker='o',label=title,c=colors[1+i])
    ax[0,0].set(title='固定起点完成率（%）',ylim=(-4,106));ax[0,0].legend(loc='lower right')
    for i,(key,title) in enumerate([('force_rms_N','力残差中位数（N）'),('net_N','净力中位数（N）')]):
        b=ax[(i+1)//2,(i+1)%2];b.set_yscale('log')
        b.axhline(tags['old']['fixed15'][key]['new'][0],color=colors[0],ls='--',label='旧双头')
        x=[t for t,p in zip(times,a) if p['fixed15']['n_new']==60]
        y=[p['fixed15'][key]['new'][0] for p in a if p['fixed15']['n_new']==60]
        b.scatter(x,y,c=colors[1],s=45,label='新版全部完成的存档')
        b.set(title='旋转球第 15 轮   '+title);b.legend()
    z=ax[1,1]
    for key,title,c in [('direction_low_fraction','方向峰值导数 < 0.02',colors[1]),('scale_low_fraction','尺度控制导数 < 0.0001',colors[2])]:
        z.plot([s['step']/10000 for s in rows[::10]],[100*np.mean([s[key] for s in rows[j:j+10]]) for j in range(0,len(rows),10)],color=c,label=title,lw=1.3)
    z.set(title='训练时低导数比例（%）');z.legend()
    for b in ax.flat:
        kind(b);b.set(xlabel='参数更新（万步）',xlim=(0,51))
    fig.savefig(root/'progress.png',dpi=145);plt.close(fig)
    if not focus:return
    fig,axs=plt.subplots(2,2,figsize=(13,7.7),layout='constrained')
    fig.suptitle('同起点连续仿真   |   关闭线搜索，每帧 15 轮',fontsize=17)
    for ax1,k,label in zip(axs.flat,['angle_deg',*names],['五层平均跟转角（°）','力残差（N）','净力（N）','SOC-FB（J）']):
        for i,tag in enumerate(['old',focus]):
            r=obs(tag,'none')
            if not r:continue
            ax1.plot([x['frame'] for x in r],[x[k] for x in r],c=colors[i],lw=1.25,label=('旧双头' if tag=='old' else f'新版 {int(tag)//10000} 万步')+f'，{len(r)} 帧')
        if k!='angle_deg':ax1.set_yscale('log')
        ax1.set(title=label,xlabel='帧号',xlim=(601,1200));kind(ax1);ax1.legend()
    fig.savefig(root/f'continuous_{focus}.png',dpi=145);plt.close(fig)
if __name__=='__main__':
    tags=['old']+[p.stem for p in sorted((root/'checks').glob('*.json'))]
    d={k:analysis(k) for k in tags}
    extra={k:analysis(k) for k in ("calibrated","bounded","bounded100","unit","separate","current")
           if (root/"matched"/k/"fixed.json").is_file()}
    table({"old":d["old"],**extra,**d})
    rows=readlog()
    write(root/'performance.json',performance(rows))
    focus=next((tag for tag in reversed(tags) if tag!='old' and 'long' in d[tag]),None)
    plot(d,rows,focus)
    print(tags,focus)
