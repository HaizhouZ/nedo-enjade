from pathlib import Path
import base64
p=Path(__file__).resolve().parent
s="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FB 法向接触等高线</title>
<style>body{margin:2vh auto;width:min(98%,1400px);font:16px system-ui,sans-serif;color:#17344a}nav,section{display:flex;align-items:center;gap:12px;flex-wrap:wrap;background:#edf4f7;padding:12px 18px;border-radius:10px}button{font:inherit;padding:.45em 1em;border:0;border-radius:6px;background:#fff;color:#193a50;cursor:pointer}button[aria-pressed=true]{background:#184866;color:white}input{width:min(30vw,300px);accent-color:#184866}figure{position:relative;margin:10px 0}img{display:block;width:100%}i{position:absolute;border:2px solid #142e49;background:#ffc243;box-shadow:0 0 0 2px white;width:9px;height:9px;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none}section{justify-content:space-evenly;font-variant-numeric:tabular-nums}small{color:#536779}p{padding:0 2%;line-height:1.65}</style>
<nav><button id="zoom">零点附近</button><button id="pathbtn">第 855 帧</button><label for="idx">外迭代</label><input type="range" min="5" max="15" value="5" id="idx"><b id="step"></b><small>在任一图上移动光标查看读数</small></nav>
<figure id="fig"><img id="plot" alt="FB 二维等高线"><i></i><i></i><i></i></figure>
<section id="read"></section><p>横轴为修正间隙，纵轴为局部柔度乘以法向乘子。滑块定位到实测接触点。读数按 enjade 的 compliant 分支公式计算，固定 fb_scale = 100。互补项对间隙的偏导与法向接触力是不同的量。</p>
<script>
const [boxes,pts]=DATA, images=IMAGES;
let full=false;const $=id=>document.getElementById(id);
function draw(x,y){
const r=Math.hypot(x,y),phi=r-x-y,a=1-x/r,b=1-y/r,k=a/(1.01*b+.01*a*a+.01*a);
document.querySelectorAll('i').forEach((el,j)=>{let [l,t,w,h]=boxes[j];el.style.left=(l+w*(x+60)/120)*100+'%';el.style.top=(t+h*(1-y/(full?1400:300)))*100+'%'});
$('read').innerHTML=['g = '+x.toFixed(2)+' μm','Cλ = '+y.toFixed(2)+' μm','Ψ = '+(.5*phi*phi).toFixed(3)+' μm²','∂Ψ/∂g = '+(r?-a*phi:0).toFixed(3)+' μm','CKₙ = '+(r?k.toFixed(3):'未定义')].map(v=>'<b>'+v+'</b>').join('');
}
function mode(v){full=v;$('plot').src=images[+v];$('zoom').setAttribute('aria-pressed',!v);$('pathbtn').setAttribute('aria-pressed',v);let [j,x,y]=pts[$('idx').value-5];$('step').textContent=j;draw(...(v?[x,y]:[-10,100]))}
$('idx').oninput=()=>mode(true);$('zoom').onclick=()=>mode(false);$('pathbtn').onclick=()=>mode(true);
$('fig').onpointermove=e=>{let r=$('fig').getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;for(let [l,t,w,h] of boxes){if(x>=l&&x<=l+w&&y>=t&&y<=t+h)draw((x-l)/w*120-60,(1-(y-t)/h)*(full?1400:300))}};
$('fig').onpointerleave=()=>mode(full);mode(false)
</script></html>"""
import json
s=s.replace('DATA',(p/'contour_data.json').read_text()).replace('IMAGES',json.dumps(['data:image/png;base64,'+base64.b64encode((p/f).read_bytes()).decode() for f in ('fb_contour.png','fb_path.png')]))
(p/'fb_contour.html').write_text(s)
