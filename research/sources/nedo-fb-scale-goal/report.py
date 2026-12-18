"""Read only existing JSON logs. No torch import, training, or simulator."""
import json, csv
from pathlib import Path
from statistics import median
from functools import lru_cache

base=Path(__file__).resolve().parent
rates={'plain':[300],'vlog':[300],'vlog2':[300],'cutmsg':[300],'mixed':[300,120,60],'context':[300,120,60]}
seeds=(317,7421,2511)
lines=[]
def printline(line=''): lines.append(line)

@lru_cache(None)
def records(name,hz):
    assert hz in rates[name]
    data={}
    for seed in seeds:
        path=base/name/'long50'/('' if seed==317 else f'seed{seed}')/f'hz{hz}.json'
        obj=json.loads(path.read_text())
        assert obj['step']==6000 and obj['hz']==hz and obj['iterations']==50 and obj['seed']==seed
        for r in obj['records']:
            key=(seed,r['family'])
            assert r['hz']==hz
            data.setdefault(key,{})[r['outer']]=r
    assert len(data)==27
    return data

def initial(mark):
    r=mark[min(mark)]
    return r['clip'],r['frame'],r['fingerprint'],r['target_sha']

def pair(a,b,hz):
    x,y=records(a,hz),records(b,hz)
    assert x.keys()==y.keys()
    assert all(initial(x[k])==initial(y[k]) for k in x)
    for t in (1,5,15,50):
        common=[k for k in x if x[k].get(t,{}).get('valid') and y[k].get(t,{}).get('valid')]
        force=lambda d:[d[k][t]['force_rms_N'] for k in common]
        f,g=force(x),force(y)
        printline(f'| {a} → {b} | 1/{hz} | {t} | {len(g)}/27 | {median(f):.5g} | {median(g):.5g} | {sum(i>j for i,j in zip(f,g))} | {max(g):.5g} |')

def main():
    printline('# 已有短训记录的配对汇总')
    printline()
    printline('每次只比较训练分布内的 dt。3 个抽样种子 × 9 个场景，同一记录的初值、材料、接触参数及当次驱动目标已用哈希核对。固定起点，后续每个模型自行推进。所有力指标均为 trial 自由顶点的力残差 RMS，单位 N。每行取共同有效样本的中位数，末列为这些样本中的最大值。完整数据见 [逐轮 CSV](paired.csv)。')
    printline()
    printline('| A → B | dt 秒 | 轮 | 共同有效 | A 中位 | B 中位 | B 更低数 | B 最差 |')
    printline('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a,b in [('plain','vlog'),('plain','vlog2'),('cutmsg','vlog'),('mixed','context')]:
        for hz in rates[b]: pair(a,b,hz)
    printline()
    printline('plain 是同目标重训的一阶直接位移 GNN。vlog 使用固定单位的向量消息和可逆长度编码，vlog2 只换初始化。cutmsg 冻结 vlog，去掉读出层的邻居向量，保留网络内部消息。mixed 与 context 在三个 dt 上训练，context 额外输入 dt、质量、杨氏模量和厚度。该对照同时改变四个输入。固定 dt 组和混合组的训练窗口也不同，表中不跨组比较。')
    printline()
    printline('| 模型 | dt 秒 | 完成 50 轮 | 50 轮较 15 轮更低 | 最差 N | 失败记录（抽样种子、场景、帧、轮、状态） |')
    printline('|---|---:|---:|---:|---:|---|')
    fields='model seed family clip frame hz outer valid status fingerprint target_sha initial_rhs_N force_rms_N net_N max_vertex_N soc_J step_m slope_J'.split()
    with (base/'paired.csv').open('w',newline='') as fh:
        csvout=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore')
        csvout.writeheader()
        for name,rs in rates.items():
            for hz in rs:
                data=records(name,hz)
                failures=[]; forces=[]; improved=0
                for (seed,family),values in data.items():
                    assert initial(values)[:3]==initial(records('vlog',300)[seed,family])[:3]
                    for r in values.values():
                        csvout.writerow(dict(r,model=name,seed=seed))
                    r=values[max(values)]
                    if r['valid']:
                        assert r['outer']==50
                        forces.append(r['force_rms_N'])
                        improved+=r['force_rms_N']<values[15]['force_rms_N']
                    else:
                        failures.append(f"{seed} {family} {r['frame']} {r['outer']} {r.get('status')}")
                text=' / '.join(failures) or '无'
                printline(f'| {name} | 1/{hz} | {len(forces)}/27 | {improved} | {max(forces):.5g} | {text} |')
    printline()
    printline('轮 0 为首次网络预测之前的原生状态检查。没有重抽补位。训练为 batch 8、6000 次更新预算，数据种子 317，失败会改变在线采样轨迹。两组初始化为 317 和 591。plainlog 评估中止，未用于结论。原始向量直接线性混合的 vector 训练最后记录于 2200 步，之后遇到 CUDA 非法访存，原因未定位。')
    (base/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
