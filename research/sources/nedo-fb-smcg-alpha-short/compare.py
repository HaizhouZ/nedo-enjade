import json
import statistics as st
from pathlib import Path

cases=['0','0.001']
tests=['val_006000','direct']
allframes={}
for s in cases:
    for mode in tests:
        f=Path('lambda-'+s)/(mode+'.json')
        if not f.exists():continue
        data=json.loads(f.read_text())
        assert data['step']==6000 and data['direct']==(mode=='direct')
        frames={}
        for row in data['records']:
            frames.setdefault((row['family'],row['frame'],row['clip']),{})[row['outer']]=row
        assert len(frames)==9
        if allframes:assert set(frames)==set(next(iter(allframes.values())))
        allframes[s,mode]=frames
assert allframes
names={'human_vto':'VTO','layered':'双层','layered3':'三层','layered4':'四层','moving_obstacle':'运动障碍物','moving_support_2_layers':'双层运动支撑面','moving_support_3_layers':'三层运动支撑面','moving_support_4_layers':'四层运动支撑面','obstacle':'障碍物'}
title=lambda s,m: ('无正则' if s=='0' else '正则')+(' + SMCG' if m=='val_006000' else '直接输出')
out=['# 单头 SMCG 系数正则短测','', '两组各训练 6000 步，初始种子 317。λ 为 0 或 0.001 J。相同起点、相同步数、训练中使用 SMCG 推进，验证时分别使用 SMCG 或网络直接输出。','', '## 第 15 轮 trial 的自由顶点力残差 RMS（N）','', '| 场景与帧 | '+ ' | '.join(title(*k) for k in allframes)+' |','|---|'+'---:|'*len(allframes)]
for frame in sorted(next(iter(allframes.values()))):
    row=[]
    for x in allframes.values():
        trial=x[frame]
        end=trial[max(trial)]
        row.append(f"{end['force_rms_N']:.5g}" if end['valid'] else f"第 {end['outer']} 轮失败（状态 {end['status']}）")
    out.append('| '+names.get(frame[0],frame[0])+' '+str(frame[1])+' | '+' | '.join(row)+' |')
out+=['','## 逐帧配对比较','','同一行只比较两边都完成 15 轮的起点。失败单列。','', '| A | B | 共同完成 | A 中位数 N | B 中位数 N | B 更低 |','|---|---|---:|---:|---:|---:|']
for k,l in [((s,'val_006000'),(s,'direct')) for s in cases]+[(('0',mode),('0.001',mode)) for mode in tests]:
    if k not in allframes or l not in allframes:continue
    a,b=allframes[k],allframes[l]
    good=[f for f in a if all(x[f].get(15,{}).get('valid') for x in [a,b])]
    def med(x,t):return st.median(x[f][t]['force_rms_N'] for f in good)
    if good:
        out.append(f'| {title(*k)} | {title(*l)} | {len(good)} | {med(a,15):.5g} | {med(b,15):.5g} | {sum(b[f][15]["force_rms_N"]<a[f][15]["force_rms_N"] for f in good)} |')
        print(title(*k),title(*l),len(good),[(t,round(med(a,t),5),round(med(b,t),5)) for t in [1,5,10,15]])
out+=['','## 训练统计','','编译版平均吞吐包含日志计时区间内的换批与重置，不含首次场景构建及训练后验证。系数和幅值按全部有效训练样本取中位数。','', '| λ | 步/秒 | 有效比例 | α 误差绝对值 | α 在 [0.75, 1.25] 内 | 网络位移 RMS μm | 修正后位移 RMS μm | 梯度范数中位数 |','|---:|---:|---:|---:|---:|---:|---:|---:|']
for s,stats in json.load(open('summary.json')).items():
    if stats['step']!=6000:continue
    z=stats['all']
    out.append(f"| {s} | {stats['speed']:.1f} | {stats['valid']:.2%} | {z['median'][1]:.3f} | {z['close']:.2%} | {1e6*z['median'][3]:.1f} | {1e6*z['median'][4]:.1f} | {stats['grad_median']:.1f} |")
Path('comparison.md').write_text('\n'.join(out)+'\n')
