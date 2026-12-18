"""Offline status page. No trainer or GPU imports."""
import html,json,time,os
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
root=Path(__file__).resolve().parent/'full'
from full_speed import report
def render():
    state=json.loads((root/'monitor.json').read_text())
    last=state['latest'];t=state['step']
    rows=[json.loads(r) for r in (root/'metrics.jsonl').read_text().splitlines()]
    url=(root/'run_url').read_text().strip() if (root/'run_url').exists() else ''
    alive=state['train_exit'] is None and Path('/proc/'+(root/'train.pid').read_text().strip()).exists()
    done=state['validation_done']
    title='训练中' if alive else '训练与验证结束' if done and state['train_exit']=='0' else '等待验证' if state['train_exit']=='0' else '训练中断'
    def fmt(x):
        return '—' if x is None else f'{x:,.4g}'
    def tab(name,heads,items):
        return '<h2>'+name+'</h2><div><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in heads)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in vs)+'</tr>'for vs in items)+'</tbody></table></div>'
    out='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'''
    if alive or not done:out+='<meta http-equiv="refresh" content="15">'
    out+='''<title>Graph Mamba 训练监控</title><style>
body{background:#f3f6f9;color:#152c3c;max-width:1020px;margin:3em auto;padding:0 18px;font:16px system-ui;font-variant-numeric:tabular-nums}
h1{font-size:26px}h2{font-size:18px;margin-top:2em}p{color:#456079}a{color:#07665b}b{color:#9a420d}progress{width:100%;accent-color:#138278}div{overflow:auto;border-radius:10px}table{background:white;width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{text-align:right;padding:9px 12px;border-bottom:1px solid #e5edf3}th{background:#163950;color:white}td:first-child,th:first-child{text-align:left}
</style>'''
    out+=f'<h1>Graph Mamba　{title}　{t:,} / 500,000</h1><progress value="{t}" max="500000"></progress>'
    out+=f'<p>{datetime.fromtimestamp(state["updated"],ZoneInfo("Asia/Shanghai")):%Y-%m-%d %H:%M:%S}　{last["source"]}　近期 {state["window_sps"]:.1f} 步/s　<a href="{html.escape(url)}">W&amp;B</a></p>'
    if state['alerts']:out+='<b>'+html.escape(' · '.join(state['alerts']))+'</b>'
    try:
        speed=report()
    except (json.JSONDecodeError,KeyError):
        return False
    if speed['sps']:
        out+=f'<p>11 类场景等步数，含切换和并发验证　{speed["sps"]:.1f} 步/s　预计剩余训练 {speed["eta_s"]/60:.1f} 分钟</p>'
    else:
        out+=f'<p>已完成 {speed["covered"]}/11 类场景的计时，等待本轮覆盖全部场景再估计剩余时间。</p>'
    blocks=[b for b in speed['blocks'] if b['stage']=='reuse']
    out+=tab('最近完成的场景 · 每段 2,400 步',['截至步数','场景','全程步/s','去掉前100步后步/s','有效样本'],[[x['last'],x['scene'],round(x['sps'],1),round(x['replay'],1),f"{x['accepted']:.2%}"] for x in blocks[-11:][::-1]])
    out+=tab('最近训练窗口',['截至步数','有效样本','裁剪比例','梯度范数','参数距 EMA','最大位移分量 mm','超 100 mm 批次'],[[t,f"{last['accepted']:.1%}",f"{last['clip_fraction']:.1%}",fmt(last['grad_norm']),fmt(last['ema_distance']),fmt(last['peak_mm']),f"{last['over100mm']:.1%}"]])
    if 'guard_from_step' in last:
        out+=f'<p>自第 {last["guard_from_step"]:,} 步起，四倍残差与零步长只记录，不再重置。以下为最近训练窗口的样本占比。</p>'
        out+=tab('缩步与重置',['平均 α','缩步','零步','满足原四倍条件','几何重置','数值或原生错误重置'],[[fmt(last['alpha_mean']),*[f"{last[k]:.2%}" for k in ('short_frac','zero_frac','would_terminate_4x_frac','geometry_reset_frac','invalid_reset_frac')]]])
        out+=tab('帧内轮次覆盖',['首轮','第 15 轮及以后','有效打分中第 15 轮及以后','进入第 15 轮次数'],[[*[f"{last[k]:.2%}" for k in ('first_frac','late_frac','late_scored_frac')],last['reached15']]])
    out+=tab('原始位移打分',['动力学二次增量 J','SOC 项 J','无效打分比例','物理 merit J'],[[fmt(last[k]) for k in ('natural_J','soc_J','invalid_score_frac','merit')]])
    out+=tab('固定 60 个旋转球起点 · 力残差 RMS（N）',['步数','权重','完成 15 轮','首轮中位数','第 5 轮','第 15 轮','末轮 P90','末轮优于首轮'],[[r['step'],r['tag'],str(r['n15'])+'/60',fmt(r.get('force1_N')),fmt(r.get('force5_N')),fmt(r.get('force15_N')),fmt(r.get('p90_15_N')),r['better15']] for r in rows[::-1] if r['kind']=='sphere'])
    out+='<p>力残差只统计当轮有效样本。未完成样本计入总数。live 为实时权重，ema 为指数移动平均权重。</p>'
    out+=tab('九组留出验证 · 15 轮',['步数','权重','首帧完成','次帧完成','次帧提交','首帧中位数 N','次帧中位数 N'],[[r['step'],r['tag'],r['complete'],r['warm_complete'],r['warm_committed'],fmt(r['median_force_rms_N']),fmt(r['warm_median_force_rms_N'])]for r in rows[::-1] if r['kind']=='val'])
    out+=tab('连续旋转测试',['步数','权重','失败帧','角度 °','残差 N','滑移 m/s'],[[r['step'],r['tag'],r.get('failed_frame','—'),fmt(r.get('angle_deg')),fmt(r.get('force_rms_N')),fmt(r.get('slip_m_s'))]for r in rows[::-1] if r['kind']=='spin'])
    tmp=root/'status.tmp';tmp.write_text(out+'</html>');tmp.replace(root/'status.html')
    return state['train_exit'] is not None and (state['train_exit']!='0' or done)
while not render():time.sleep(10)
