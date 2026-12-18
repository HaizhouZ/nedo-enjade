from law import *
raw=pd.read_csv('raw_FFF.csv')
z=np.load('packets_FFF_F.npz')
q=z['counts'].cumsum()
m=z['rows'].astype('f')
out=[]
for i in [168,2382,1161,1665,639,1640,1785,2311]:
 x=m[q[i-1]:q[i]].astype(float)
 L=x[:,3];p=x[:,2];w=x[:,6]
 f=F(x,L);c=C(x,L);u=-x[:,12]*(c-f)
 a=(L==0)&(p>0)&(p<=w)
 k=np.argmin(a*u)
 row=[i,i//8+1,i%8,raw.loc[i,'j'],*x[k,[0,1]],p[k]*1e6,L[k],x[k,4],x[k,5],w[k]*1e6,x[k,7],1e6*x[k,12],f[k],c[k],1e6*raw.loc[i,'FB'],1e6*u[k],1e6*(raw.loc[i,'FB']+u[k]),1e6*raw.loc[i,'law'],1e6*raw.loc[i,'C']]
 out.append(row)
a=pd.DataFrame(out,columns='idx iteration slot j key0 key1 depth_um load compliance inv width_um weight dz_um FB_N C_N before_uJ change_uJ after_one_uJ after_all_uJ native_C_uJ'.split())
print(a.round(6).to_string(index=False));a.to_csv('examples.csv',index=False)
