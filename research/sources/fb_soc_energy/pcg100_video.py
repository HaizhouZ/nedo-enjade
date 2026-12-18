import cv2 as cv,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
cv.setNumThreads(1)
@lru_cache(None)
def font(size,bold=False):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size,index=2)
def angle(z):return np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
data=[]
for path in ['rollout/PCG5x8_settled.npz','../contact3/rollout/PCG5x100_settled.npz','linear500k/fbclip_settled.npz','linear500k/fblinearfast_settled.npz']:
 with np.load(path) as f:
  assert str(f['error'])=='null' and len(f['trial'])==1800
  q=f['trial'][599:].reshape(-1,5,2601,3);q[0]=f['q'][599].reshape(5,2601,3)
  z=q[...,0].astype(float)+1j*q[...,1]
  a=angle(z).mean(1);data.append((z,a));print(path,a[600],a[-1])
  if len(data)>1:np.testing.assert_array_equal(z[0],data[0][0][0])
b=np.load('../long_fb/full.npz')['body'][600:,:2562];spin=angle(b[...,0].astype(float)-1j*b[...,2])
W,H=1920,800
fg='#eff5ff';muted='#a8bdce';gold='#ffbf68'
base=Image.new('RGB',(W,H),'#0b121c');dr=ImageDraw.Draw(base)
def label(x,y,s,size,col=fg,bold=False,anchor='mm'):
 dr.text((x,y),s,font=font(size,bold),fill=col,anchor=anchor)
label(32,43,'旋转球  /  五层布料',32,fg,True,'lm')
label(1885,44,'俯视图     ·     0.3× 慢放     ·     300 Hz     ·     摩擦系数 0.6',22,muted,False,'rm')
for j,title in enumerate(['PCG   5 × 8','PCG   5 × 100','NeDO   原版输入','NeDO   线性输入']):
 x=240+j*480
 dr.rounded_rectangle((x-230,91,x+230,725),16,fill='#111f2c',outline='#294058',width=1)
 label(x,133,title,29,fg,True)
 label(x,173,'原生 enjade' if j<2 else '500k 权重   /   15 轮',18,muted)
 label(x,628,'五层平均跟转角',19,muted)
label(30,761,'白色箭头为球的朝向，橙点标记各层布料的同一角点。',20,muted,False,'lm')
label(1886,761,'旋转 2 秒    /    停转后观察 2 秒',20,muted,False,'rm')
base=np.asarray(base).copy()
p=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1920x800 -r 30 -i - -c:v libx264 -preset veryfast -crf 16 -threads 4 -pix_fmt yuv420p -movflags +faststart linear500k/pcg100_comparison.mp4'.split(),stdin=subprocess.PIPE)
for i in range(0,1201,3):
 im=base.copy()
 cv.line(im,(34,81),(34+round(1852*i/1200),81),(77,198,187),3,cv.LINE_AA)
 for j,(z,a) in enumerate(data):
  x=240+j*480;y=398
  def pt(w):return np.stack([x+309*w.real,y-309*w.imag],-1).round().astype('int32')
  cv.circle(im,(x,y),62,(49,66,82),-1,cv.LINE_AA)
  for l in range(5):
   grid=pt(z[i,l]).reshape(51,51,2)
   cv.polylines(im,[np.ascontiguousarray(v) for g in (grid,grid.transpose(1,0,2)) for v in g[::5]],False,(57,100,139) if l!=4 else (79,219,205),1,cv.LINE_AA)
  for l in range(5):cv.circle(im,tuple(pt(z[i,l,0])),4,(255,188,96),-1,cv.LINE_AA)
  cv.arrowedLine(im,(x,y),tuple(pt(.2*np.exp(1j*np.deg2rad(spin[i])))),(249,248,242),3,cv.LINE_AA,tipLength=.2)
 pic=Image.fromarray(im);dr=ImageDraw.Draw(pic)
 label(882,44,f'{"旋转中" if i<600 else "转满一圈" if i==600 else "已停转"}     球体 {spin[i]:.1f}°     {i/300:.2f} s',25,gold,True)
 for j,(z,a) in enumerate(data):label(240+j*480,675,f'{a[i]:.1f}°',38,fg,True)
 if i==600:pic.resize((960,400)).save('linear500k/pcg100_preview.png')
 frame=pic.tobytes()
 for _ in range(31 if i in (600,1200) else 1):p.stdin.write(frame)
p.stdin.close();assert p.wait()==0
