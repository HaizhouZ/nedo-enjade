from pathlib import Path
for tag in ('cubic_al_high','cubic_al_embedded_high'):
 d=Path('..')/tag
 assert not (d/'train').exists()
 f=d/'fb.py'
 s=f.read_text().replace('a=500000 N/m^2','a=16000000 N/m^2')
 line='        self.owners=[s.owner for s in samples]'
 assert s.count(line)==1
 s=s.replace(line,line+'''
        from enjade.common.fields import Field
        self.al_headers = [torch.from_dlpack(o.integration.integers)[0,Field.al_a].view(torch.float32) for o in self.owners]
        for value in self.al_headers:
            value.fill_(16000000.)
''').replace('        a,b,c=self.stats;', '''        al_a=float(self.pool.world.al_headers[0].item())
        assert al_a==16000000.,al_a
        a,b,c=self.stats;''').replace('return dict(source=self.pool.source,post_fb','return dict(cubic_a=al_a,source=self.pool.source,post_fb')
 f.write_text(s)
 f=d/'verify.py'
 s=f.read_text().replace('5.e5','1.6e7').replace('5e5','1.6e7')
 f.write_text(s)
 f=d/'kprobe.py'
 s=f.read_text().replace("os.environ.get('LEVELS','500000')","os.environ.get('LEVELS','16000000')")
 f.write_text(s)
