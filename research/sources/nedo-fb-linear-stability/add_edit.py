from pathlib import Path as P
d=P('training/nedo_fb')
p=d/'scale_memory.py'
s=p.read_text().replace("class NativeDual",'''def edit_log_scale(previous, target, raw_rate):
    """Minimize ||x - previous||^2 + softplus(raw_rate) ||x - target||^2."""
    tau=F.softplus(raw_rate.float())
    return previous+(tau/(1.+tau))*(target-previous)


class NativeDual''').replace("if cfg.arm=='delta' else None","""if cfg.arm in ('delta','edit') else None
        if cfg.arm=='edit':
            self.write_rate=nn.Linear(cfg.width,3)
            nn.init.zeros_(self.write_rate.weight)
            nn.init.constant_(self.write_rate.bias,math.log(math.expm1(1.)))
            nn.init.zeros_(self.scale_head[2].bias)""").replace('''        delta=NormalizeBackward.apply(2.*torch.tanh(raw_z/2.)-1.)
        logs=(prev+delta).clamp_min(MIN_LOG_SCALE)''','''        if self.cfg.arm=='edit':
            origin=math.log(self.initial_scale)
            desired=raw_z+origin
            new=edit_log_scale(prev,desired,self.write_rate(v))
            logs=NormalizeBackward.apply(new).clamp_min(MIN_LOG_SCALE)
            delta=logs-prev
        else:
            delta=NormalizeBackward.apply(2.*torch.tanh(raw_z/2.)-1.)
            logs=(prev+delta).clamp_min(MIN_LOG_SCALE)''')
p.write_text(s)
p=d/'model.py';p.write_text(p.read_text().replace('("native","delta")','("native","delta","edit")'))
p=d/'protocol.py'
s=p.read_text().replace('("native","delta")','("native","delta","edit")').replace('if self.arm=="delta":','if self.arm in ("delta","edit"):').replace('        return data','''        if self.arm=="edit":
            data.update(activation="tanh direction, linear absolute log-scale target",write="softplus rate, positive weighted least squares",retention="1/(1+softplus(rate))")
        return data''').replace('    "native": dict(','''    "edit": dict(heads="tanh+memory+log-target",probe="edit"),
    "native": dict(''')
p.write_text(s)
p=d/'optim.py'
p.write_text(p.read_text().replace('if config.arm=="delta":','if config.arm in ("delta","edit"):').replace('        rest=[p','        if config.arm=="edit":exceptions.append(network.write_rate.bias)\n        rest=[p'))
p=P("local.sh");p.write_text(p.read_text().replace('native|delta|','native|edit|delta|'))
p=P('trace_proposals.py');p.write_text(p.read_text().replace('("native","delta")','("native","delta","edit")'))
