exec(open('isolate_report.py').read().split('rows=[]')[0])
rng=np.random.default_rng(317)
W=np.zeros((2001,60))
W[0]=a
for i in range(1,len(W)):W[i,rng.choice(60,8,replace=False)]=1./8
B=(1-W*8)/52
def test(g):
 g=(g+g.T)/2
 def q(w):return np.einsum('ij,ij->i',w@g,w)
 A=q(W-B);U=q(W+B)
 z=np.sqrt(A/U)*100
 return z[0],np.median(z[1:]),(z[1:]<z[0]).mean(),np.sqrt(A[0]),np.sqrt(U[0])
allrows=[]
for k in 'FC':
 d=np.load('range_'+k+'.npz')
 for n in d:
  for i,g in enumerate(d[n]):allrows.append([k,n,i,*test(g)])
 d=np.load(f'isolated_{k}500000.npz')
 for p in ['K_weighted','K_weighted_native','K_permuted','K_permuted_native','K_natural','G_natural','K_top_native','K_top_perm_native','K_linear_read','rep_hidden','rep_hidden_avg','rep_head_act']:
  allrows.append([k,p,0,*test(d[p])])
r=pd.DataFrame(allrows,columns='law sample trial actual shuffle rank abs_diff abs_sum'.split())
print(r.groupby(['law','sample']).median().round(3).to_string())
r.to_csv('range_control.csv',index=False)
