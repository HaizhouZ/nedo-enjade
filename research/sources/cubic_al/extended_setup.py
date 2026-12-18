from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'cold.py').read_text()
s=s.replace("f'cold_{tag}.csv'","f'extended_{tag}.csv'").replace("for j in range(1,16):","for j in range(1,51):").replace("   reset(k)","   if k%20!=15:continue\n   reset(k)")
assert 'if k%20!=15' in s
for arm in ['cubic_al','cubic_al_embedded','cubic_al_control_fb']:
 d=root.parent/arm
 (d/'extended.py').write_text(s)
