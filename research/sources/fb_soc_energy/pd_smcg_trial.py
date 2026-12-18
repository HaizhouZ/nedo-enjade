"""Replay one matched outer with the frozen enjade Schur matrix and existing 2D SMCG."""
import json
import torch
from training.enjade_matrix import apply_cloth_matrix_views
from training.smcg_step import projected_basis, projected_step
from pd_load_probe import fb, out, pause_if_requested, view
from enjade.common.fields import Field


def compare(k, state, owner, op, line, restore, x0):
    restore()
    n = state.n
    rhs = state.force().clone()
    pred, _ = fb.exact_step(state.net, -rhs, state.hist, state.mask, state.graph)
    prev = state.hist.last_update.clone()
    u, v, second = projected_basis(pred.double(), prev.double())
    # Use precisely the assembly used by the benchmark's native search.
    owner.pcg.initialize()
    owner.assembly()
    assert not line.diag.any()
    def action(col):
        padded = torch.zeros_like(line.direction)
        padded[:n] = col[0]
        return apply_cloth_matrix_views(line.views, padded)[None, :n].double()
    au, av = action(u), action(v)
    native_rhs = line.rhs[None,:n].double()
    diff = float((rhs-native_rhs).norm()/rhs.norm())
    # Keep the same pre-step force as the learned optimizer.
    g = -rhs.double()
    smcg = projected_step(u, v, second, g, au, av).float()
    one = projected_step(u, v*0, second & False, g, au, av*0).float()
    native_smcg = projected_step(u, v, second, -native_rhs, au, av).float()
    mass = op.s[0, int(op.i[0,Field.particle_mass]):][:n].double()
    lever = torch.stack((-x0[:n,1],x0[:n,0],x0[:n,0]*0),1).double()
    inertia = (mass[:,None]*lever.square()).sum()
    result = dict(frame=k, outer=15, second=bool(second.item()), rhs_relative_difference=diff,
                  projected_matrix=[[float((u*au).sum()),float((u*av).sum())],
                                    [float((v*au).sum()),float((v*av).sum())]], branches={})
    for label, delta, search in [('learned',pred,True),('smcg1',one,False),('smcg2',smcg,False),('smcg2_ls',smcg,True),('native_system_smcg2',native_smcg,False),('native_system_smcg2_ls',native_smcg,True)]:
        restore()
        pause_if_requested(torch.cuda.synchronize)
        def propose(full):
            p = torch.zeros_like(full)
            p[:,:n] = delta
            return line(p) if search else p
        state.search = propose
        state.step(False)
        valid = bool(state.result[0]) and not bool(view(owner.integration.status)[0,2])
        entry = dict(valid=valid, requested_rms_um=float(delta.double().norm()/n**.5)*1e6)
        if search:
            entry['alpha'] = float(line.stats[0,0])
        if valid:
            actual = op.x[:n].double()-x0[:n].double()
            loss, _, dyn, normal, tangent, r = state.local.score(state,state.force())
            entry.update(rms_um=float(actual.norm()/n**.5)*1e6,
                         angle_deg=float(((mass[:,None]*lever*actual).sum()/inertia).rad2deg()),
                         force_rms_N=float(r.norm()/n**.5),loss=float(loss), dyn=float(dyn))
        result['branches'][label] = entry
    print(json.dumps(result),flush=True)
    (out/f'smcg_matched_{k}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
