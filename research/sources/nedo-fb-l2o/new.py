from pathlib import Path
d=Path('candidate/training/nedo_fb')
p=d/'policy.py'
s=p.read_text().replace('            ratio(env[..., 3:4], a),\n','').replace('nn.Linear(width + 9, width','nn.Linear(width + 8, width').replace('nn.Linear(4 * width, width','nn.Linear(4 * width, 18')
i=s.index('        z = mat(torch.cat')
j=s.index('        d = synthesis',i)
s=s[:i]+'''        h = F.leaky_relu(mat(torch.cat((norms,scal),-1),1),0.1)
        skip = (v * h.unsqueeze(2)).sum(-1)
        # Predict the residual in the 18 input channels directly. Passing it
        # through the learned 96x18 encoder again would hide 78 rows from
        # every state. The skip and residual have fixed fan-in factors.
        r = mat(F.leaky_relu(mat(h,2),0.1),3)
        res = (vec * r.unsqueeze(-1)).sum(-2)
        c = skip / math.sqrt(3*self.width) + res / math.sqrt(3*18)
'''+s[j:]
p.write_text(s)
p=d/'protocol.py'
p.write_text(p.read_text().replace('nedo-fb-l2o-v1','nedo-fb-l2o-v2').replace('fixed contraction 1/sqrt(3*width)','fixed skip, direct 18-channel residual'))
