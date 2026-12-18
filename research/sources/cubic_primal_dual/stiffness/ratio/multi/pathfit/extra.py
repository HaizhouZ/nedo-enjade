def dist():
 fig,aa=plt.subplots(2,2,figsize=(12,7.6))
 fig.subplots_adjust(left=.07,right=.975,top=.815,bottom=.11,hspace=.48,wspace=.22)
 fig.text(.026,.936,'力残差分布与配对误差',fontsize=18,weight='bold')
 fig.text(.028,.887,'沿用上一轮 108 个状态的 50 轮记录。上图比较分布形状，下图保留每个状态的对应关系。',color='#456178')
 for ax,i in zip(aa[0],[15,50]):
  y=d[d.step==i]
  for col,color,label in [('npost',blue,'NeDO'),('bpost',orange,'Block Jacobi')]:
   xs=np.sort(y[col]);ax.step(xs,np.arange(1,109)/108,color=color,lw=2,where='post',label=label)
  ax.set_xscale('log');ax.set_xlim(2e-5,5e3);ax.set_ylim(0,1.02);ax.yaxis.set_major_formatter(pct);ax.legend(loc='upper left',fontsize=9)
  ax.set_title(f'第 {i} 轮   |   力残差累积分布',weight='bold');ax.set_xlabel('力残差阈值  /  mN');ax.set_ylabel('低于阈值的状态占比')
 ax=aa[1,0]
 v=d.pivot(index='key',columns='step',values='npost').values
 w=d.pivot(index='key',columns='step',values='bpost').values
 ge=lambda a,b: np.exp(np.mean(np.abs(np.log(a)-np.log(b)),axis=0))
 g=ge(np.sort(v,axis=0),np.sort(w,axis=0));h=ge(v,w)
 ax.plot(np.arange(1,51),g,color=teal,label='按分位数匹配',lw=2)
 ax.plot(np.arange(1,51),h,color=purple,label='按同一状态匹配',lw=2)
 ax.set_title('50 轮对照   |   残差倍差的几何平均',weight='bold');it(ax);ax.set_ylim(1,6.5);ax.set_xlabel('帧内迭代轮数')
 ax.legend(loc='upper right',fontsize=9);ax.set_ylabel('较大值 / 较小值')
 ax=aa[1,1]
 z=np.log10(w/v)
 order=np.concatenate([v.index.to_numpy() for _,v in end.sort_values('key').reset_index(drop=True).groupby('scene')])
 colors=__import__('matplotlib').colors.LinearSegmentedColormap.from_list('diff',[orange,'#fffaf5',blue])
 a=ax.imshow(z[order],vmin=-1,vmax=1,extent=[.5,50.5,108,0],aspect='auto',interpolation='nearest',cmap=colors)
 ax.grid(False)
 for y in range(12,108,12):ax.axhline(y,color='white',lw=1.2)
 ax.set_yticks(np.arange(6,108,12),[v.replace('移动支撑面 ','动支撑 ') for v in names.values()],fontsize=8)
 ax.set_xticks([1,5,15,30,40,50]);ax.set_xlabel('帧内迭代轮数');ax.set_title('逐状态   |   Block Jacobi 残差 / NeDO 残差',weight='bold')
 cb=fig.colorbar(a,ax=ax,pad=.025,aspect=24);cb.set_ticks([-1,0,1],labels=['≤0.1','1','≥10']);cb.ax.tick_params(labelsize=8)
 fig.text(.028,.021,'左下按分位数匹配时，两种方法各自排序后配对。右下每行对应一个状态，橙色表示 Block Jacobi 残差更低，蓝色表示 NeDO 更低。',fontsize=9,color='#456178')
 pd.DataFrame(dict(step=np.arange(1,51),sorted_factor=g,paired_factor=h)).to_csv(p/'distribution.csv',index=False)
 return fig
