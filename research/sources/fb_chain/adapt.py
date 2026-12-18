from pathlib import Path
s=Path('../official_fb/fb.py').read_text()
s=s.replace('class WorldBatch:', '''from chain import Contact
CHAIN=os.environ.get("CHAIN","1")=="1"
class WorldBatch:''').replace('        self.capture=None','''        self.chain=[Contact(o) for o in self.owners] if CHAIN and net.training else []
        self.diagnostics=rest.new_zeros(4)
        self.capture=None''').replace('            be.load_proposal(full,enabled)','''            if train and self.chain:
                for op in self.chain:op.snapshot()
            be.load_proposal(full,enabled)''').replace('            rms=g.square().mean((1,2)).sqrt()', '''            rms=g.square().mean((1,2)).sqrt()
            if train and self.chain:
                correction=torch.zeros_like(full)
                for op,dest,v in zip(self.chain,correction.unbind(),full.unbind()):op.score(v,dest)
                extra=correction.index_select(0,sel).index_select(1,self.idx)
                self.diagnostics.copy_(torch.stack([op.metric for op in self.chain]).index_select(0,sel).sum(0))
                g=torch.where(ok[:,None,None],g+extra,0.)''').replace('        return dict(source=self.pool.source,','''        e,d,n,v=self.pool.world.diagnostics.tolist()
        return dict(contact_work=e/8,force_check=math.sqrt(d/max(n,1e-20)),via_l2=math.sqrt(v),source=self.pool.source,''').replace("gradient='post-eval frozen FB local potential -rhs'","gradient='post local FB work, differentiated recovery and FB coefficients' if CHAIN else 'frozen -rhs'").replace('            # Local FB potential VJP, frozen dual state, contact set and FB coefficients.', '            # Replace the frozen contact gradient below, keeping the native bulk gradient.')
Path('fb.py').write_text(s)
