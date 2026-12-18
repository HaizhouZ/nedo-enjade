from choose import *
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap,PowerNorm,TwoSlopeNorm
import json,base64
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','mathtext.fontset':'dejavusans','axes.edgecolor':'#c7d3da','text.color':'#183348','axes.labelcolor':'#274256','xtick.color':'#445c73','ytick.color':'#445c73','axes.unicode_minus':True,'font.size':11})
idx,a=get(855)
g,v,k,p=a[:,idx==65000035122607].squeeze()
pts=pd.DataFrame(dict(outer=np.arange(5,16),g_um=g,scaled_multiplier_um=v,assembled_KC=k,geometric_gap_um=-p))
pts.to_csv(d/'contact855.csv',index=False)
def field(x,y):
 r=np.hypot(x,y)
 A=1-x/r;B=1-y/r
 phi=r-x-y;D=1.01*B+.01*A**2
 assert (phi-D*(10000-y)-A*(100-.01*y)<0).all()
 return .5*phi**2,-A*phi,A/(D+.01*A)
print('max error',max(abs(field(g,v)[-1]-k)))
c1=LinearSegmentedColormap.from_list('azure',['#f5fafb','#b4e3e2','#6abbbb','#3589a4','#1b4f79','#132c51'])
c2=LinearSegmentedColormap.from_list('heat',['#264c86','#69b4d4','#f8faf4','#f1ab6a','#9f372a'])
c3=LinearSegmentedColormap.from_list('warm',['#f5f7fb','#b9d5e8','#639cbd','#386890','#21335b'])
S=['互补误差','对间隙的偏导','装配法向刚度']
T=[r'$\Psi = \frac{1}{2}\,\phi^2$   (μm²)',r'$\partial\Psi/\partial g=\phi\,(g/r-1)$   (μm)',r'$C\,K_n$   （无量纲）']
coords=[]
for full in (False,True):
 ytop=1400 if full else 300
 x=np.linspace(-60,60,801);y=np.linspace(.000001,ytop,801)
 X,Y=np.meshgrid(x,y);Z=field(X,Y)
 fig=plt.figure(figsize=(14,5.95),dpi=150,facecolor='white')
 fig.text(.052,.921,'FB 法向接触   /   '+('第 855 帧的单点轨迹' if full else '零点附近的等高线'),fontsize=18,weight='bold')
 fig.text(.052,.850,r'$y=C\lambda,\quad r=\sqrt{g^2+y^2},\quad \phi=r-g-y$'+'       |       '+('数字为外迭代轮次，连线只表示先后顺序' if full else '虚线为修正间隙零点')+'       |       compliant 分支，fb_scale = 100',fontsize=11.5,color='#496279')
 for i,(Z0,cm,norm,levels,ticks) in enumerate(zip(Z,[c1,c2,c3],[PowerNorm(.35,vmin=0,vmax=7200),TwoSlopeNorm(0,-240,60),mpl.colors.Normalize(0,50.2)],[[50,200,450,800,1600,3000,5000],[-160,-100,-60,-30,-10,10,30,45],[2,5,10,20,30,40,48]],[[0,50,400,1600,4000,7200],[-240,-120,0,30,60],[0,10,20,30,40,50]])):
  left=.054+i*.326
  ax=fig.add_axes([left,.245,.273,.455])
  if not full:coords.append([left,.300,.273,.455])
  fig.text(left,.761,S[i],fontsize=13,weight='bold')
  fig.text(left,.715,T[i],fontsize=10)
  img=ax.imshow(Z0,extent=(-60,60,0,ytop),origin='lower',aspect='auto',norm=norm,cmap=cm,interpolation='bilinear')
  cs=ax.contour(X,Y,Z0,levels=levels,colors='#183348',linewidths=.68,alpha=.65)
  if not full:
   positions=[]
   for curves in cs.allsegs:
    seg=max(curves,key=len)
    valid=seg[(abs(seg[:,0])<56)&(seg[:,1]>15)&(seg[:,1]<280)]
    if len(valid):positions.append(valid[len(valid)*2//3])
   labels=ax.clabel(cs,fmt='%g',fontsize=8.3,inline_spacing=3,manual=positions)
   for l in labels:
    l.set_color('#10263d');l.set_alpha(1);l.set_path_effects([pe.withStroke(linewidth=2.2,foreground='white')])
  ax.axvline(0,c=['#374c61','#374c61','#ffdd89'][i],ls=(0,(4,4)),lw=1.2)
  if full:
   ax.plot(g,v,color='#ffb53d',lw=1.6,path_effects=[pe.withStroke(linewidth=3,foreground='#192f47')])
   for j,(xx,yy) in enumerate(zip(g,v)):
    num=j+5
    ax.scatter(xx,yy,s=28,facecolor='#ffca58',edgecolor='#192f47',lw=1,zorder=4)
    dx,dy={5:(10,3),6:(-9,2),7:(-10,1),8:(-10,1),9:(-11,1),10:(-13,1),11:(12,1),12:(16,2),13:(13,0),14:(-13,0),15:(-14,1)}[num]
    ax.annotate(str(num),(xx,yy),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',weight='bold',fontsize=9,color='#10263d',path_effects=[pe.withStroke(linewidth=2.7,foreground='white')])
  ax.set_xticks(np.arange(-60,61,20));ax.set_xlabel('修正间隙  $g$  (μm)',fontsize=10,labelpad=3)
  if i==0:ax.set_ylabel(r'缩放乘子  $C\lambda$  (μm)',fontsize=10)
  ax.tick_params(labelsize=9,length=2,pad=3)
  bar=fig.colorbar(img,cax=fig.add_axes([left,.102,.273,.021]),orientation='horizontal',ticks=ticks)
  bar.ax.tick_params(labelsize=8.7,length=2,pad=2)
 fig.text(.054,.012,'左、中图仅描述 FB 互补项。右图取 enjade 的法向线性化系数。'+('  轨迹只展示一个接触点。' if full else '  原点处 FB 函数不可微。'),fontsize=9,color='#496279')
 fig.savefig(d/('fb_path.png' if full else 'fb_contour.png'))
 plt.close(fig)
(d/'contour_data.json').write_text(json.dumps([coords,pts.values.tolist()]))
