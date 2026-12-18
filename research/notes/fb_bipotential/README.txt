# One prediction per outer iteration with contact bipotential gaps

Run `bash start.sh` to start or resume the 500k run. The supervisor yields to other GPU clients. Check progress with `python status.py`. Checkpoints and optimizer state are local in train. Resume uses a cold pool. The final evaluation uses fixed60.py, report.py and panel.py. The sphere benchmark checks identical starting contact records against the archived FB500 replay. Percentages are per-frame trial dissipation deficits divided by maximum dissipation power, with zero denominators excluded from paired percentages.

## Objective

The pre-update trial defines geometry, contact keys, stencils J, material tangent A including inertia, bulk force b, normal n and compliance c. The native pre-assembly RHS is b + sum J^T F. No reference displacement is used. Given one prediction d, compute raw = F - K Jd, L = positive_part(n dot raw), T = projection of raw_t to the disk of radius mu L. This follows the assembly-only freeze setting. Enjade still runs its own recovery, trial advance, contact refresh and DAT. The scoring kernels do not write to the simulation. History uses the transported presolve multiplier secant on matched contacts.

On free coordinates use r = A d - b - sum J^T (L n + T). W is the positive reciprocal of the frozen diagonal including contact. The equilibrium term is 0.5 r^T W r. This is a metric choice and has the same zeros as force balance for finite positive W. The tangential gap is mu L norm(s) + T dot s for the relative tangential displacement s after the proposal. Both are in joules.

For raw trial gap x, rho = c * fb_inverse and compliant width w, set u = max(x,-w). Define psi(L) = integral from 0 to L of min(rho t,w) dt for nonnegative L. The normal term is psi(L) + L u + min(u,0)^2 / (2 rho) + (x-u)^2 / (2 rho). The first three terms form the Fenchel gap on the feasible domain. The last term gives a finite extension for penetration past the hard limit. The terms are summed with unit weights. A zero requires force balance, normal complementarity and tangential maximum dissipation for the frozen geometry. A zero may be unreachable in a single native recovery. This is a training merit with a linearized bulk model, not a claim of a global nonlinear potential.

The custom reverse pass applies the transpose of the projected recovery, including changing friction radius and the dual dependence of all three terms. Derivatives stop at the outer boundary. At nonsmooth points the code selects one branch. Network parameter gradients are normalized per example. Inference uses the native FB step without auxiliary corrections or scoring kernels.

## Checks

Run `bash run verify.py moving_support_2_layers human_layered human_vto >verify_shard.log` then `python fd_summary.py`. This checks directional derivatives along normalized analytic gradients at three proposals on two samples per family, with a central step of 2e-7 m. The finite difference checks the implemented scalar, not physical equivalence of the full nonlinear solver. The bench directory is an isolated 650-step smoke run before sharding the energy reduction. The full run starts from seed 317.
