from pathlib import Path as P
d=P('training/nedo_fb')
p=d/'protocol.py'
s=p.read_text().replace('        return data','''        if self.arm in ("native","delta"):
            data.update(activation="tanh on direction, 2*tanh(z/2)-1 on log increment",min_log_scale=-20.)
            if self.arm=="delta":
                data.update(scale_memory=dict(keys=8,values=32,source="GDN2 eq9",force="log1p(free RMS in N)",norm="RMSNorm before SiLU gate",state="detached on accepted outer, reset on reseed"))
        return data''').replace('    "control": {},','''    "control": {},
    "native": dict(heads="original-tanh",probe="native"),
    "delta": dict(heads="original-tanh+scale-memory",probe="delta"),''')
p.write_text(s)
p=d/'model.py'
s=p.read_text().replace('    net=LinearAblation().to(device)','''    from .scale_memory import NativeDual
    net=(NativeDual(CONFIG) if CONFIG.arm in ("native","delta") else LinearAblation()).to(device)''')
p.write_text(s)
p=d/'fb.py'
s=p.read_text().replace('        self.hist = net.initial_history(rest)','''        self.hist = net.initial_history(rest)
        self.memory = net.initial_memory(rest) if getattr(net,"memory",None) is not None else None''').replace('            self.hist[cold] = 0','''            self.hist[cold] = 0
            if self.memory is not None:self.memory[cold]=0''').replace('            trace=train,','''            trace=train,
            **({"memory":self.memory.index_select(0,sel)} if self.memory is not None else {}),''').replace('            h.index_copy_(0, sel, hn)','''            h.index_copy_(0, sel, hn)
            if self.memory is not None:
                self.memory.index_copy_(0,sel,torch.where(ok[:,None,None],self.net.next_memory,self.memory.index_select(0,sel)))''')
p.write_text(s)
p=d/'optim.py'
s=p.read_text().replace('    optimizers = {','''    if config.arm=="delta":
        exceptions=[network.memory.dt_bias,network.memory.log_rate]
        rest=[p for p in other if all(p is not t for t in exceptions)]
        other=[dict(params=rest),dict(params=exceptions,weight_decay=0.)]
    optimizers = {''')
p.write_text(s)
p=d/'train.py'
p.write_text(p.read_text().replace('"zero-initialized readout"','"zero direction and neutral scale increment at initialization"'))
p=P("local.sh")
p.write_text(p.read_text().replace('control|penalty|','native|delta|control|penalty|'))
