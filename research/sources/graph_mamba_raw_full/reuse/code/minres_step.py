"""Bounded residual damping. The loss still uses the symmetric natural quadratic."""
import os,torch
from training.enjade_matrix import apply_cloth_matrix_views
from soc_action import add_contact_action
from soc import natural_increment

def propose(w,full):
    local=w.local
    def action(o):
        i=local.index[o]
        op=local.contacts[o]
        n=op.n
        d=full[i]
        enabled=(local.diag[o]==0).all().int().reshape(1)
        ad=apply_cloth_matrix_views(local.views[o],d,enabled)
        b=local.be.outputs[o][:n]
        if w.damp:
            jac=ad.clone()
            add_contact_action(op,d,jac,enabled,True)
            z=jac[:n]
            a=((z*b).sum()/z.square().sum().clamp_min(1.e-30)).clamp(0.,1.)
            w.coeff[i].copy_(a)
        if w.net.training or os.environ.get('EVAL_SCORE')=='1':
            add_contact_action(op,d,ad,enabled)
            t=w.coeff[i] if not w.raw_score else 1.
            q,grad=natural_increment(t*d[:n],t*ad[:n],b)
            local.frozen[o]=(q,grad,enabled)
    w.stage(action)
    a=w.coeff.index_select(0,w.sel)
    return full*w.coeff[:,None,None],a

def transition(w,d,enabled,score,shadow=False):
    be=w.backend
    be.load_proposal(d,enabled)
    def advance(o):
        op=w.local.contacts[o]
        if shadow:
            w.branch.counterfactual(be,o,op,d[w.local.index[o]])
            return
        op.apply(op.g,d[w.local.index[o]],1)
        be.advance(lambda fn:fn(o))
        op.apply(be.outputs[o],op.x,2)
        if score:op.apply(op.g,op.eq_seed,3)
    w.stage(advance)
    post=w.force()
    if score:return post,w.local.score(w,post,scored=True)
    return post,None
