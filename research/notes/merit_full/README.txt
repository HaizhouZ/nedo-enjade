# FB merit retraining

Start or resume with `bash start.sh`. Check the last records with `python status.py`.
The training directory is train500. Only checkpoint.pt from this directory can resume this run.
The two probe directories are discarded experiments with DAT masks. The production run uses neither mask.

The native forward step remains unchanged. The scalar for one correction is the change in shell, damping and inertia energy plus the local contact work defined in potential.py. Use generate.py to regenerate local_generated.py. The VJP combines native bulk forces with derivatives of local response, recovered force, tangent transport, mesh geometry and post-eval compliance. Geometry uses the accepted anchor. The energy uses the trial. Every valid sample contributes, including contacts with truncated anchors. The discrete contact stencil, selected piecewise branches and the native DAT admission ratios are treated as given. Ratios are inferred componentwise from prior anchor, accepted anchor and trial, using unity for zero motion. The native admission solver itself is outside autograd. History is detached at correction boundaries. No per-head gradient normalization is used.

The scalar total is not logged. contact_work is the contact term at the logged step. post_fb_rhs_rms_median is a window statistic for the native trial RHS. backprop_fraction counts contributing samples over the logging interval. mesh_rows counts the mesh rows in the logged update.

The reference checks use real frame 900 snapshots from the previous FB500 replay. Run check.py 5 15 in the enjade Python environment for directional finite differences. Run bash checks.sh for compiled VJP comparisons. Final validation replays the fixed sphere and 27 held-out frames for 200 corrections against the previous FB500 weights. The legacy key chain denotes this run in the comparison scripts.
