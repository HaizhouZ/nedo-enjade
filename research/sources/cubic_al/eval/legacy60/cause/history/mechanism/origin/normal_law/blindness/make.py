from pathlib import Path
d=Path(__file__).resolve().parent
s=(d.parent/'signpost.py').read_text().replace('root=Path(__file__).resolve().parent.parent','root=Path(__file__).resolve().parents[2]').replace("root/'normal_law'/f'feedback_", "root/'normal_law'/'blindness'/f'feedback_")
s=s.replace("   if arm=='base':take=depth< -1000","""   change=(((u[ids.clamp_min(0)]*norm[:,None]).sum(2)*wt)*(ids>=0)).sum(1)
   entry=(depth+change<=0)&(lam==0)&(depth>0)
   if arm=='entry':take=entry
   elif arm=='rest':take=~entry
   elif arm=='base':take=depth< -1000""")
s=s.replace("   if arm=='all':","   if arm in ('entry','rest','all'):").replace("    corr+=floorFB-(calc.double()*u[idx,2]).sum()", """    from enjade.common.fields import Field as fld
    w=I[fld.plane_width].view(torch.float32)
    entering=(prior==0)&(p>0)&(p+u[idx,2]<=0)&(pc>0)
    frac=pc*inv
    den=(1+5*inv)*pc
    soft=(w>0)&(2*p-den*w/frac.clamp_min(1.e-30)+2*w<0)
    fb=torch.where(soft,2*p/((1+7*inv)*pc).clamp_min(1.e-30),(2*p-2*w)/den.clamp_min(1.e-30))
    swap=((fb-calc).double()*u[idx,2]*entering).sum()
    total=floorFB-(calc.double()*u[idx,2]).sum()
    corr+= swap if arm=='entry' else total-swap if arm=='rest' else total""")
# the static plane's normal load has no velocity-dependent term, verified at setup
(d/'entry_train.py').write_text(s)
