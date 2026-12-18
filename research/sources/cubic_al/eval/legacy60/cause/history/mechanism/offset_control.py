from pathlib import Path
s=Path(__file__).with_name('splice.py').read_text().replace('splice_{law}.csv','blind_offset_{law}.csv')
s=s[:s.index('  for direction in [0,1]')] + """  for direction in [0]:
   base=0
   signals=torch.as_tensor(np.load(dest/'ctrl_F_F.npy'),device='cuda')
   good=~np.isin(np.arange(605,1201,10),[745,805,825,845,855,1075,1095,1195])
   delta=signals[:,:,3]-signals[:,:,0]
   for arm in ['loo','easy','easy_z','easy_early','easy_zearly','easy_late']:
    v=torch.zeros(60,15,5,device='cuda')
    if arm=='loo':
     for i in range(60):v[i,:,2:]=delta[torch.arange(60,device='cuda')!=i].median(0).values
    else:
     v[:,:,2:]=delta[good].median(0).values
     if '_z' in arm:v[:,:,2:4]=0.
     if 'early' in arm:v[:,5:,2:]=0.
     if 'late' in arm:v[:,:5,2:]=0.
""" +s[s.index('    for i,k in enumerate(range(605'):];exec(compile(s,__file__,'exec'))
