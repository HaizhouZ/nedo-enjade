import pandas as pd,numpy as np
z=pd.read_csv('impact.csv')
z['Csign_Frest']=z.signal_sign_only.where(z.input=='F',z.signal_size_only)
z['Fsign_Crest']=z.signal_sign_only.where(z.input=='C',z.signal_size_only)
z['tot']=z.avg_C-z.avg_F
z['sign']=(z.Csign_Frest-z.avg_F+z.avg_C-z.Fsign_Crest)/2
z['other']=z.tot-z.sign
r=z[['source','ck','input','avg_F','Csign_Frest','Fsign_Crest','avg_C','tot','sign','other','signflip','fb_shrink','c_shrink','gF','gC']];print(r.round(4).to_string(index=False));print(r.mean(numeric_only=True).round(4));r.to_csv('gradient_effect.csv',index=False)
print('u', sum(z.Csign_Frest>z.avg_F),sum(z.avg_C>z.Fsign_Crest))
print('complete',np.mean(z.signed),np.mean(z.magnitude))
