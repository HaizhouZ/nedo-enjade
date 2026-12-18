import numpy as np,scipy.linalg as la
z=np.load('../fb_tail/geom.npz');f=z['f'];x=z['x']
def graph(i):
 t=f[(f[:,0]//2601)==i]%2601
 a=np.zeros((2601,2601))
 for j in range(3):a[t[:,j],t[:,(j+1)%3]]=1
 return np.maximum(a,a.T)
a=graph(0)
for i in range(5):assert np.array_equal(a,graph(i))
D=a.sum(1)
l,U=la.eigh(np.eye(len(a))-a/np.sqrt(D[:,None]*D[None,:]))
print(l[[0,1,8,9,64,65,512,513,-1]])
np.savez('basis.npz',U=U,D=D,l=l)
