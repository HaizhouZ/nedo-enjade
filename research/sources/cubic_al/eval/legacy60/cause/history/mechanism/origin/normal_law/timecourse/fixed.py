from pathlib import Path
s=Path(__file__).with_name('monitor.py').read_text().replace(' wb=pool.world;',""" if mode=='four':
  pool.queue=['moving_support_4_layers'];pool.rotate()
 wb=pool.world;""").replace("train=mode!='panel'","train=False").replace("get('N',120","get('N',80")
s=s.replace("   sel=torch.randperm(12,generator=gen)[:8].tolist()",'''   sel=list(range(8))
   if (i-1)%10==0:
    pool.sampler.rng.seed(9831+i)
    for e in pool.episodes[:8]:
     e.recorded_window_length=10000
     e.budget=e.remaining=10
     e.can_continue=False
    pool.sampler.reseed(pool.episodes[:8],wb.stage,window=1,continuous=False)
    wb.prepare(sel,sel)
   else:
    for e in pool.episodes[:8]: e.remaining-=1''')
s=s[:s.index('   good=')] +s[s.index('  print(mode,law'):]
s=s.replace('postV.norm(dim=1)','postV.double().norm(dim=1)').replace('   rows=res.tolist()',"""   rows=res.tolist()
   if (i-1)%10==0:
    import hashlib
    v=torch.stack(be.trials)[:8].index_select(1,wb.idx)-wb.hist.last_update[:8]
    with open(d/f'{mode}_{law}_inputs.csv','a') as f:
     for k in sel:
      e=pool.episodes[k]
      print(ck,i,k,e.check['frame'],e.probe.clip.fb_scale,e.physics.fb_width,hashlib.md5(e.probe.clip.positions[e.check['frame']].tobytes()).hexdigest(),file=f,sep=',')""")
exec(compile(s,__file__,'exec'))
