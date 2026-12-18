# SOC-FB trial energy gradient

This standalone experiment is based on ../fb_soc_schur. Run from this directory with bash run fb.py short 6000. The short experiment starts from seed 317, uses the official learning rate at each step, and saves optimizer state. Previously trained diagonal-residual checkpoints are incompatible for resume. Run bash run paired.py to evaluate the short weights on the fixed 60 initial states with native line search. Training itself does not run a line search.

For one proposed displacement d at x, take the first variation of

    E_bulk(x+d) - E_bulk(x) - sum lambda(d) dot J_post d + sum Phi_SOC(x+d, lambda(d))

where Phi_SOC denotes half the squared scaled SOC-FB residual, with the existing hard cap. E_bulk includes implicit Euler inertia and native elastic forces. Its post-trial gradient is evaluated by bulk.Free. The training path does not reconstruct its scalar value. loss is null. contact_objective_J covers only the two contact terms, can be negative, and is not the total loss. balance_rms is the RMS over scalar components. The independent paired evaluation uses vector RMS per free vertex.

The gradient is the physical imbalance plus the explicit SOC-FB derivative and the recovery transpose applied to (partial_lambda Phi_SOC - J_post d). Recovery differentiates the actual chosen branch. The recovery stencil is the saved pre-refresh stencil and the contact work uses the refreshed stencil. Discrete pairing, normals, weights and compliance are frozen during the local derivative. Unmatched contacts use the same zero multiplier initialization as inference. No reverse path through earlier iterations or DAT. This incremental virtual-work objective has no claimed global potential for the nonconservative friction law.

Tests use bash run check_schur.py for the branch and local SOC derivatives, bash run audit_work.py for mesh and support data, and python stats.py for short-run diagnostics. The mesh check differentiates the contact scalar with a cached branch tangent and uses the native bulk first variation. It does not independently differentiate shell energy.
