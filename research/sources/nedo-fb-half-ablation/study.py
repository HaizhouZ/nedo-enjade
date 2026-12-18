"""Report the matched, training-free trial tests and the complete compiled training logs."""
from pathlib import Path as P
import json,csv,time,statistics,sys,math
from zoneinfo import ZoneInfo
from datetime import datetime
from results import train,agg,save,pct,terminal,targets
from report import load,meta

names={'half':'两项都保留','A':'只保留尺度正则','B':'只保留方向正则','C':'两项都去掉'}
base=P('../nedo-fb-linear-stability/jobs/half')
def root(arm):return base if arm=='half' else P('jobs')/arm
def describe(rows, metric, dest, prefix):
    vals=[float(r[metric]) for r in rows]
    for q in (.5,.9,1.):dest[f'{prefix}_{metric}_p{int(100*q)}']=pct(vals,q)
def detail(arm,step):
    folder=root(arm)
    f=folder/'checks'/f'{step:06d}.json'
    if not f.exists():return None
    checked=json.loads(f.read_text())
    assert checked['starts_match'] and checked['step']==step
    out=dict(arm=arm,step=step,completed_held=checked['complete_50'],completed_sphere=checked['complete_15_sphere'])
    old=load(base/'validation',step)
    cur=load(folder/'validation',step)
    assert set(old)==set(cur) and all(meta(old[k][1])==meta(cur[k][1]) for k in cur)
    for k in cur:
        if k[0]==7421 and cur[k][1]['clip'].startswith('human_vto/') and cur[k][1]['frame']==152:
            r=cur[k].get(50,{})
            out['vto152_N']=r.get('force_rms_N') if r.get('valid') else None
    v={k:y[50] for k,y in cur.items() if 50 in y and y[50]['valid']}
    v0={k:y[50] for k,y in old.items() if 50 in y and y[50]['valid']}
    s,s0=terminal(folder,step),terminal(base,step)
    assert len(v)==out['completed_held'] and len(s)==out['completed_sphere']
    assert all(int(k) in range(605,1201,10) for k in s)
    for label,a,b in [('held',v,v0),('sphere',s,s0)]:
        common=a.keys() & b.keys()
        out[label+'_paired']=len(common)
        for metric in ('force_rms_N','net_N','soc_J'):
            describe(a.values(),metric,out,label)
            out[f'{label}_{metric}_wins']=sum(float(a[k][metric])<float(b[k][metric]) for k in common)
    response=folder/'response'/f'{step:06d}.csv'
    if response.exists():
        warm=[r for r in csv.DictReader(response.open()) if int(r['t'])!=1]
        assert len(warm)==360
        out['zero_peak']=sum(float(v['fixed_um'])==0 for v in warm)
        out['far_ratio']=pct([float(v['remote_weak_um'])/float(v['weak_um']) for v in warm if float(v['share'])>=.25 and float(v['weak_um'])>0])
        out['joint_max_um']=max(float(v['joint_max_um']) for v in warm)
    rot=folder/f'rotation_{step}.json'
    if not rot.exists() and arm=='half' and step in (100000,250000):rot=folder/f'screen/{step:06d}-1.json'
    if rot.exists():
        data=json.loads(rot.read_text())
        assert data['step']==step and data['frames_requested']==600 and data['protocol']['eval_iterations']==15
        records=data['records']
        good=[r for r in records if r['valid']]
        out.update(frames=len(good),complete=data['complete'],failure_frame=None if data['complete'] else records[-1]['frame'])
        if data['complete']:
            assert len(good)==600
            out['angle_deg']=good[-1]['angle_deg']
            for metric in ('force_rms_N','net_N','soc_J'):describe(good,metric,out,'long')
    return out
def fmt(x):
    if x is None or not math.isfinite(x):return '—'
    return f'{x:.4g}'
def current():
    now=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')
    table=['# 去饱和双头正则消融','',f'上海时间 {now} 更新。每组目标 500,000 步，batch 8，初始种子 317，dt 1/300 秒。历史对数尺度偏移保留 50%。','',
       '## 训练','','|组别|输出正则|步数|全程步/秒|接受率|几何拒绝|非法尺度|跳过更新|最大方向幅值|训练记录|','|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    done=True
    windows=[];ev=[]
    for arm,desc in names.items():
        folder=root(arm)
        rows=train(folder/'run/train.jsonl')
        st=agg(rows)
        link=(folder/'run_url').read_text().strip() if (folder/'run_url').is_file() else ''
        table.append(f"|{arm}|{desc}|{st['through']:,}|{st['speed']:.1f}|{st['accepted']:.4%}|{int(st['geometries'])}|{int(st['invalid'])}|{int(st['skips'])}|{st['max_direction']:.3g}|[W&B]({link})|")
        done &= (folder/'done').exists() and (folder/'checks/500000.json').exists() and (folder/'rotation_500000.json').exists() and (folder/'response/500000.csv').exists()
        for k in sorted(set([st['through']]+[t for t in targets if t<=st['through']])):
            w=[x for x in rows if x['step']<=k]
            windows.append(dict(arm=arm,**agg(w),memory_gib=max(x['memory_gib'] for x in w)))
            if k not in targets:continue
            line=detail(arm,k)
            if line is not None:ev.append(line)
    table+=['','## 同起点验证','','所有力均以 N 计。27 个留出样本各求解 50 轮，60 个固定旋转球起点各求解 15 轮。误差中位数只统计完成的样本。VTO 列为种子 7421 的第 152 帧。','',
            '|步数|组别|留出完成|留出力 RMS|VTO|固定完成|固定力 RMS|固定净力|','|---:|---|---:|---:|---:|---:|---:|---:|']
    ev.sort(key=lambda x:(x['step'],list(names).index(x['arm'])))
    for v in ev:
        table.append(f"|{v['step']:,}|{v['arm']}|{v['completed_held']}/27|{fmt(v['held_force_rms_N_p50'])}|{fmt(v.get('vto152_N'))}|{v['completed_sphere']}/60|{fmt(v['sphere_force_rms_N_p50'])}|{fmt(v['sphere_net_N_p50'])}|")
    table+=['','## 连续旋转球','','每帧 15 轮，共 600 帧，关闭线搜索和重试。仅统计试探位置的结果。未跑完的轨迹只报告完成帧数。每个存档采用一次完整测试的记录。','',
            '|步数|组别|完成帧|角度 °|力 RMS 中位数 N|净力中位数 N|净力 P90 N|SOC 中位数 μJ|','|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in ev:
        if 'frames' not in v:continue
        table.append(f"|{v['step']:,}|{v['arm']}|{v['frames']}/600|{fmt(v.get('angle_deg'))}|{fmt(v.get('long_force_rms_N_p50'))}|{fmt(v.get('long_net_N_p50'))}|{fmt(v.get('long_net_N_p90'))}|{fmt(v.get('long_soc_J_p50',float('nan'))*1e6)}|")
    table+=['','half 沿用本轮前已经完成的同配置单种子实验。A、B 在局域网服务器运行，C 在本地运行。GPU 及执行环境会影响速度和浮点轨迹。不同模型在接受和拒绝后会走出不同状态，训练期间的样本也可能随之变化。','',
             '[分阶段训练统计](windows.csv) · [验证与逐样本胜出次数](matched.csv)']
    save('windows.csv',windows);save('matched.csv',ev)
    P('study.tmp').write_text('\n'.join(table)+'\n');P('study.tmp').replace('study.md')
    return done
if __name__=='__main__':
    while True:
        if current() or '--loop' not in sys.argv:break
        time.sleep(30)
