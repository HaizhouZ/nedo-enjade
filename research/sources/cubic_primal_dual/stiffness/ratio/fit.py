import numpy as np,csv
def read(tag):
 return np.genfromtxt(tag+'.csv',delimiter=',',names=True,dtype=None,encoding=None)
def med(tag,sub=5,j=15,col='chi'):
 a=read(tag);return np.median(a[col][(a['frame']%20==sub)&(a['j']==j)].reshape(-1,5),0)
if __name__=='__main__':
 target=med('fb')
 print('target',target)
 fit=[]
 for tag,*abc in csv.reader(open('both.csv')):
  val=med(tag)
  score=np.abs(np.log(val/target))
  fit.append((score.max(),tag,abc,val))
 for row in sorted(fit)[:5]: print(row)
 a=sorted(fit)[0]
 open('pick.csv','w').write('pick,'+','.join(a[2])+'\n')
