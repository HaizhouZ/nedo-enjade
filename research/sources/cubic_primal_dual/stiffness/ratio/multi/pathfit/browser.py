from figures import p,d,end,names
import json
cols='npost bpost nnew bnew nrep trial_um repeat_um trial_rel trial_cos fit fit_graph fit_local fit_positive force_cos'.split()
data=[]
for _,r in end.iterrows():
 y=d[d.key==r.key]
 data.append(dict(id=r.key,scene=names[r.scene],frame=r.frame,file=r.file,err=round(r.rel_path*100,2),values={k:[float('%.6g'%x) for x in y[k]] for k in cols}))
(p/'index.html').write_text("""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeDO × Block Jacobi 逐轮回放</title>
<style>
body{font:15px/1.55 system-ui;color:#172f49;max-width:1120px;margin:auto;padding:20px;background:#f5f7fa}h1{font-size:25px;margin:0}h2{font-size:16px;margin:0}p{margin:5px 0 13px;color:#526574}select,button{max-width:100%;border:1px solid #cad3df;border-radius:6px;background:white;padding:7px;color:inherit;font:inherit}button{cursor:pointer}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}main{display:grid;grid-template-columns:1fr 1fr;gap:12px}article{padding:12px;border-radius:10px;background:white;border:1px solid #dde5ee;min-width:0}svg{display:block;width:100%;touch-action:pan-y;cursor:crosshair}input{flex:1;accent-color:#165bb1}span{font-size:13px;margin-right:12px;font-weight:600;white-space:nowrap}#title{font-size:14px;overflow-wrap:anywhere}footer{font-size:13px;color:#526574;margin-top:15px} @media(max-width:760px){main{grid-template-columns:1fr}body{padding:9px}h1{font-size:20px}}</style>
<h1>NeDO 与 Block Jacobi 的帧内轨迹</h1>
<p>FB500 · 300 Hz · 阻尼 0.8 · 108 个状态按全程位置轨迹误差从小到大排列</p>
<div class="row"><select id="scene"></select><button id="prev">上一例</button><select id="sample"></select><button id="next">下一例</button></div>
<div id="title"></div><div class="row"><label id="round" for="slider"></label><input id="slider" type="range" min="1" max="50" value="15"></div>
<main></main>
<footer>第一图保留原始记录，第二图至第六图使用补采回放。补采保存了每轮自由顶点的实际 trial 位置和力向量。两次实验使用相同的输入状态与参数，结果可能因数值波动而不同。选择图中任意一轮可联动查看。<br>全程误差是两条累计位移序列之差的二范数除以 NeDO 累计位移序列的二范数。单步拟合在 NeDO 状态上逐轮使用真实输出求最佳系数。独立推进时各自更新状态和乘子。力残差取每个自由顶点的三维残差 RMS。</footer>
<script>
const A=DATA, $=id=>document.getElementById(id), sel=$('sample'),sc=$('scene'),bar=$('slider'),main=document.querySelector('main');
const C=['#165bb1','#c35417','#008575','#78549c','#76899b'];
const plots=[
['原记录 · 力残差 / mN','log',[['npost','NeDO',0],['bpost','Block Jacobi',1]]],
['补采 · 力残差 / mN','log',[['nnew','NeDO',0],['bnew','Block Jacobi',1],['nrep','NeDO 重复',4]]],
['独立推进 · 顶点位置 RMS 差 / μm','lin',[['trial_um','两方法',2],['repeat_um','NeDO 重复',4]]],
['累计位移 · 相对差','pct',[['trial_rel','两方法',1]]],
['同状态拟合 · 单步向量相对误差','pct',[['fit','全局步长',0],['fit_graph','加历史和邻居',1],['fit_local','逐顶点',2],['fit_positive','逐坐标',3]]],
['独立推进 · 向量余弦','cos',[['trial_cos','累计位移',0],['force_cos','力残差',3]]]];
function format(z,t){return t==='pct'?(100*z).toFixed(1)+'%':z===0?'0':Number(z.toPrecision(3)).toString()}
function render(){
 let a=A[+sel.value],t=+bar.value-1; $('round').textContent='第 '+(t+1)+' 轮';$('title').textContent=a.file+'   ·   ID '+a.id+'   ·   全程位置轨迹误差 '+a.err+'%';
 main.innerHTML=plots.map(([name,type,lines])=>{
 const log=type==='log',F=x=>log?Math.log10(x):x,all=lines.flatMap(([k])=>a.values[k].map(F)),lo=log?Math.floor(Math.min(...all)):type==='cos'?-1:0,hi=log?Math.ceil(Math.max(...all)):type==='cos'?1:Math.max(...all,type==='pct'?1:1e-9)*1.03;
 const X=i=>60+434*i/49,Y=y=>182-168*(y-lo)/(hi-lo);
 let b='<svg viewBox="0 0 510 211" onclick="pick(event)">';
 for(let i=0;i<5;i++){let z=lo+(hi-lo)*i/4;b+='<path stroke="#dae4e9" d="M60 '+Y(z)+'h434"/><text x="54" y="'+(Y(z)+4)+'" text-anchor="end" font-size="11" fill="#526574">'+format(log?10**z:z,type)+'</text>'}
 for(let i of [0,4,14,29,39,49]) b+='<text x="'+X(i)+'" y="201" font-size="12" text-anchor="middle" fill="#526574">'+(i+1)+'</text>';
 b+='<path stroke="#7793a5" stroke-dasharray="3 3" d="M'+X(t)+' 14v168"/>';
 let cap='';for(let [k,label,col] of lines){let v=a.values[k];b+='<polyline points="'+v.map((v,i)=>X(i)+','+Y(F(v))).join(' ')+'" fill="none" stroke="'+C[col]+'" stroke-width="2" '+(col===4?'stroke-dasharray="4 3"':'')+'/><circle cx="'+X(t)+'" cy="'+Y(F(v[t]))+'" r="3" fill="'+C[col]+'"/>';cap+='<span style="color:'+C[col]+'">'+label+' '+format(v[t],type)+'</span>'}
 return '<article><h2>'+name+'</h2>'+b+'</svg>'+cap+'</article>'
 }).join('')
}
function pick(e){const b=e.currentTarget.getBoundingClientRect();bar.value=1+Math.round(((e.clientX-b.left)*510/b.width-60)/434*49);render()}
function options(){sel.innerHTML='';A.forEach((a,i)=>{if(!sc.value||a.scene===sc.value)sel.add(new Option((i+1)+' · '+a.scene+' · 帧 '+a.frame+' · '+a.err+'%',i))});sel.selectedIndex=Math.floor((sel.length-1)/2);render()}
sc.add(new Option('全部场景',''));[...new Set(A.map(a=>a.scene))].sort().forEach(s=>sc.add(new Option(s,s)));
$('next').onclick=()=>{sel.selectedIndex=(sel.selectedIndex+1)%sel.length;render()};$('prev').onclick=()=>{sel.selectedIndex=(sel.selectedIndex+sel.length-1)%sel.length;render()};
bar.oninput=sel.onchange=render;sc.onchange=options;options();
</script></html>""".replace('DATA',json.dumps(data,ensure_ascii=False)))
