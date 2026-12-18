"""Publish snapshots only after all metrics for a run are available."""
from pathlib import Path
import csv,json,statistics,datetime,math
root=Path(__file__).resolve().parent
base=root.parent/'nedo-fb-physical-time-500k'
dirs={k:root/k for k in ['w64d1','w96d1','w128d1','w96d2','w128d2']}
dirs['w96d1']=base
def save(filename,rows):
 if not rows:return
 f=root/filename
 tmp=f.with_suffix('.tmp')
 with tmp.open('w') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
 tmp.replace(f)
def med(v):
 v=list(v)
 return statistics.median(v) if v else None
def number(v):
 return '—' if v is None else f'{v:.3g}'
def summary():
 settings=json.loads((base/'run/protocol.json').read_text())
 progress=[];values=[];rotation=[];pairs=[]
 for name,folder in dirs.items():
  data=folder/'run'
  protocol=json.loads((data/'protocol.json').read_text())
  assert protocol['objective']==settings['objective'] and protocol['enjade']==settings['enjade']
  for key in settings['config']:
   if key not in ('network','data'):assert settings['config'][key]==protocol['config'][key]
  cfg=protocol['config']['network'];w=cfg['width'];d=cfg['depth']
  assert name==f'w{w}d{d}'
  params=3*w*w+ (10+1+2+2+6)*w+6 + d*(9*w*w+10*w)
  lines=[json.loads(l) for l in (data/'train.jsonl').read_text().splitlines(True) if l.endswith('\n')]
  total=elapsed=bp=0;last=0
  for x in lines:
   if x['step']<=last:continue
   delta=x['step']-last;last=x['step']
   if delta==1:continue
   elapsed+=delta/x['steps_per_s'];total+=delta;bp+=delta*x['backprop_fraction']
  rate=total/elapsed if elapsed else 0.
  progress.append(dict(arm=name,params=params,step=last,avg_sps=round(rate,2),backprop_pct=round(100*bp/max(1,total),3),max_logged_GiB=max(r['memory_gib'] for r in lines),exit_code=(folder/'exit_code').read_text().strip() if (folder/'exit_code').exists() else None,url=(folder/'run_url').read_text().strip() if (folder/'run_url').exists() else ''))
  for v in sorted(data.glob('val_*.json')):
   val=json.loads(v.read_text());step=val['step']
   if step!=10000 and step%50000:continue
   for key in ['records','warm_records']:
    for r in val[key]:
     if r.get('outer')==15 and r['valid']:
      values.append(dict(arm=name,step=step,phase='warm' if key.startswith('warm') else 'cold',family=r['family'],clip=r['clip'],frame=r['frame'],committed=r.get('committed'),force_mN=1000*r['force_rms_N'],net_N=r['net_force_N'],soc_J=r['soc_J']))
  for step in (450000,500000):
   prefix=data/'rotation'/f'{step}_scale_only'
   fail=Path(str(prefix)+'_failure.json')
   ok=prefix.with_suffix('.json')
   if fail.exists():rotation.append(dict(arm=name,step=step,success=False,end_frame=json.loads(fail.read_text())['frame']))
   elif ok.exists():
    v=json.loads(ok.read_text())[0]
    rotation.append(dict(arm=name,step=step,success=True,end_frame=1800,angle=v['angle_deg'],slip=v['slip_m_s'],load_N=v['load_N'],median_mN=v['force_rms_N']*1000,p95_mN=v['p95_force_rms_N']*1000))
 for step in sorted(set(r['step'] for r in values)):
  for phase in ['cold','warm']:
   by={k:{(r['family'],r['clip'],r['frame']):r for r in values if r['step']==step and r['phase']==phase and r['arm']==k} for k in dirs}
   ref=by['w96d1']
   for name,h in by.items():
    if not h:continue
    keys=sorted(set(h)&set(ref))
    pairs.append(dict(arm=name,step=step,phase=phase,valid=len(h),committed=sum(bool(r['committed']) for r in h.values()) if phase=='warm' else None,paired=len(keys),median_mN=med(r['force_mN'] for r in h.values()),max_mN=max(r['force_mN'] for r in h.values()),median_net_N=med(r['net_N'] for r in h.values()),wins=sum(h[k]['force_mN']<ref[k]['force_mN'] for k in keys) if h!=ref else None,paired_gain_pct=med(100*(1-h[k]['force_mN']/ref[k]['force_mN']) for k in keys if ref[k]['force_mN']>0)))
 save('progress.csv',progress);save('frames.csv',values);save('heldout.csv',pairs);save('rollouts.csv',rotation)
 stamp=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
 text=['# 双头 NeDO 的宽度和深度消融','',f'更新于 {stamp}。w 表示隐藏通道数，d 表示图消息传递块数。96×1 使用已训练存档。','', '| 模型 | 参数量 | 步数 | 平均步/秒 | 反传样本占比 | 记录显存峰值 GiB |','|---|---:|---:|---:|---:|---:|']
 for p in progress:
  text.append(f"| [{p['arm']}]({p['url']}) | {p['params']:,} | {p['step']:,} | {p['avg_sps']} | {p['backprop_pct']}% | {p['max_logged_GiB']} |")
  print(p['arm'],p['step'],p['avg_sps'],p['backprop_pct'],p['exit_code'])
 text+=['','速度含换组等待，去掉首步初始化。不同卡上的速度只反映任务进度。128×2 使用本地工作站，其余新训练使用远程 Max-Q。','', '## 固定留出集','', '每组 9 类场景，每帧 15 轮，分别记录首帧和第二帧。表中展示所有组都已验证的步数。力残差为各场景自由顶点三维力平衡 RMS 的中位数。','']
 for st in sorted(set(r['step'] for r in pairs),reverse=True):
  gr=[r for r in pairs if r['step']==st]
  if len(gr)!=10:continue
  text += [f'### {st:,} 步','', '| 模型 | 首帧 mN | 第二帧 mN | 第二帧最大 mN | 第二帧成功提交 | 第二帧优于 96×1 |','|---|---:|---:|---:|---:|---:|']
  for k in dirs:
   a,b=[r for r in gr if r['arm']==k]
   wins='—' if b['wins'] is None else f"{b['wins']}/{b['paired']}"
   text.append(f"| {k} | {number(a['median_mN'])} | {number(b['median_mN'])} | {number(b['max_mN'])} | {b['committed']}/9 | {wins} |")
  text.append('')
 text+=['## 旋转球','', '从第 600 帧的静置状态开始，每帧 15 轮，无额外线搜索。角度取第 1200 帧，失败轨迹单列。基线按训练时的全局 RMS 评估。','', '| 模型 | 步数 | 结束帧 | 角度 ° | 滑移 m/s | 平均载荷 N |','|---|---:|---:|---:|---:|---:|']
 for p in rotation:text.append(f"| {p['arm']} | {p['step']} | {p['end_frame']} | {number(p.get('angle'))} | {number(p.get('slip'))} | {number(p.get('load_N'))} |")
 text+=['','[训练进度](progress.csv) · [逐场景](frames.csv) · [配对验证](heldout.csv) · [旋转球](rollouts.csv)']
 p=root/'results.md';tmp=p.with_suffix('.new');tmp.write_text('\n'.join(text)+'\n');tmp.replace(p)
if __name__=='__main__':summary()
