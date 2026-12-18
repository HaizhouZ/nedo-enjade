from pathlib import Path
p=Path("training/nedo_fb/policy.py")
s=p.read_text().replace("def encode(g, h, q, graph, fixed):","""def response(g, h, k):
    # Independent local fits to the last four accepted within-frame transitions.
    # A missing record has (g_prev,s)=(0,0); it is never a measurement.
    grad, s = h.unflatten(-1,(4,6)).split(3,-1)
    y = torch.cat((g.unsqueeze(-2),grad[...,:-1,:]),-2)-grad
    # A row with no displacement cannot establish an inverse response. Its
    # force is still observable in encode() and in the following difference.
    y = torch.where((s!=0).any(-1,keepdim=True),y,0.)
    sy = (s*y).sum((-2,-1)).unsqueeze(-1)
    yy = y.square().sum((-2,-1)).unsqueeze(-1)
    use = (sy>0)&(yy>0)
    # Positive least-squares fit, with a physical upper bound on compliance.
    prior = k.reciprocal()
    fit = sy/torch.where(use,yy,1.)
    return torch.where(use,torch.minimum(prior,fit),prior), use, use & (fit<prior)


def encode(g, h, q, graph, fixed, cold_only=False):""")
s=s.replace('    p = g / k','''    tau, _, _ = response(g,h,k)
    if cold_only:
        tau = k.reciprocal()
    p = tau*g''').replace("    # All five gradients use the SAME current k, even across a contact switch.","    # Convert every force with the SAME current observed inverse response.").replace("past_g / k.unsqueeze(-2)","past_g * tau.unsqueeze(-2)")
s=s.replace('old, q / k]', 'old, q / k, tau*k]').replace("    return vec, scal, a.masked_fill(fixed, 0)","    return vec, scal, (0.5*a).masked_fill(fixed, 0)").replace('nn.Linear(width + 8, width','nn.Linear(width + 10, width').replace('encode(gradient.detach(), h, q.detach(), graph, fixed)','encode(gradient.detach(), h, q.detach(), graph, fixed, self.ablation=="frozen")')
s=s.replace('    def forward(','''    @torch.no_grad()
    def classical_(self):
        # This parameter choice gives d=-tau*g. All rows have unit norm.
        u,w,j,_=[m.weight for m in self.hidden]
        u.zero_()
        u[:,0]=-1.
        w.zero_()
        t=2*math.sqrt(3/self.width)
        w[:,self.width+2:self.width+5]=t
        # The first two norms coincide for every input, so the padding cancels.
        w[:,0]=math.sqrt((1-3*t*t)/2)
        w[:,1]=-w[:,0]
        j.zero_()
        j[:,0]=1/math.sqrt(2.)
        j[:,1]=-j[:,0]
        return self

    def forward(''')
p.write_text(s)
p=Path('training/nedo_fb/protocol.py')
s=p.read_text().replace('nedo-fb-l2o-v2','nedo-fb-l2o-v3').replace('local_basis','observed_response').replace('current local and mean-neighbor g/K lengths','half sum of current local and mean-neighbor tau*g lengths').replace('            reference=', '            response="positive local BB2 over last four nonzero steps within four taps capped at 1/K, fallback 1/K",\n            reference=')
p.write_text(s)
p=Path('check_vjp.py')
s=p.read_text().replace('else "local_basis"','else "observed_response"')
p.write_text(s)
p=Path('sphere60.py')
s=p.read_text().replace('    if tag.startswith("dual"):', '''    if tag=="bb":
        from training.nedo_fb.policy import Policy
        return Policy().classical_().cuda().eval()
    if tag.startswith("frozen_"):
        model=load_model(tag[7:])
        model.ablation="frozen"
        return model
    if tag.startswith("dual"):''')
p.write_text(s)
p=Path('check_structure.py')
p.write_text(p.read_text().replace('revised/run','observed/run'))
