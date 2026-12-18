# Native endpoint contact-force audit

Run from this directory. The environment and the 300k parent are local. The baseline (native) and previous sample-conditioned projection (projected) link to the earlier 6000-update experiment. The literal arm starts from the same parent, step-300001 learning rate and a fresh optimizer. Use bash rerun.sh for the literal run and the matched evaluations. Use bash -c 'source env.sh; "$py" "$root/gpu_yield.py" --keep-memory "$py" audit.py' to repeat the force audit on an idle GPU.

- exact.py uses enjade projected_force and project_recovered_force with form -2, the line-search default inverse scale 0.01, and the plane table's friction as in soft_linesearch.py. Simulation and cancellation of the actual post force keep the training sample's random parameters. This distinction matters away from scale 100.
- audit.py compares the dot product of the signed contact gradient with the proposed displacement to endpoint_work at alpha 1. It sets c6 and c7 to zero to isolate the physical endpoint work from the linear and quadratic compensation. Mesh tests use 60 saved states at outer iterations 1, 5 and 15. The scalar Armijo test is never differentiated.
- fb.py supplies the post-evaluated bulk gradient plus the frozen-stencil signed endpoint force to dx.backward. The rollout and secant history are unchanged. This is a vector training signal, not the gradient of a claimed global scalar potential.
- warm.py restores the same trial states and history on a 300k parent rollout for all candidates, including native PCG with eight inner iterations, and verifies initial data. contact_check.py measures contact complementarity and dissipation at outer 15. Only cloth–sphere contacts are included. Energy deficit is measured as power in watts.
- panel.py checks 27 held-out frames. validate.py reports trial RHS. sphere_run.py continues the same settled frame 600 to frame 1800. Rotation is secondary and cannot establish contact feasibility.

## Results

- Direct native audit compares 180 archived states. Relative L2 errors for scalar contact work and previous projected force were 2.12e-8 and 4.58e-7 at scale 100.
- Matched warm trial medians and fixed-trajectory cold trial medians list normal FB RMS in micrometers, tangential FB RMS in micrometers, dissipation deficit in W, load in N, friction magnitude and direction contributions in W. Method 0 is enjade PCG 15×8. Label 300 denotes the parent network. Use per-frame medians to avoid letting frame 935 dominate the warm run. Runs use independently evolved parent histories, so only within-run matches are exact. Run complement.py then cold_stats.py for the fixed-trajectory evaluation.
- Panel lists baseline, previous projected and literal in order. Throughput includes pool rotations. The hot measurement excludes the first/last 100 updates of each 600-update pool.
- Geometry lists affected frames, self-crossing frames, interlayer crossing frames, obstacle crossing frames and first affected frame. all_geometry.py checks trial positions every frame after settling. The tests detect triangle intersections and do not certify clearance.
