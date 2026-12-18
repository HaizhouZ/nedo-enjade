# FB merit retraining

Start or resume with `bash start.sh`. Check the last records with `python status.py`.
The training directory is train500. Only checkpoint.pt from this directory can resume this run.
This run starts from seed 317 with no warm start. The previous experiment is preserved in ../merit_full.

The native forward step remains unchanged. The scalar for one correction is the change in shell, damping and inertia energy plus the local contact work defined in potential.py. Use generate.py to regenerate local_generated.py. The VJP combines native bulk forces with derivatives of local response, recovered force, tangential transport and post-eval compliance. Each native contact refresh supplies the vertex IDs, signed interpolation weights and normal. These remain fixed during the derivative of one correction. The trial coordinates and the trial-dependent bulk diagonal remain differentiable. No anchor or DAT tensor enters the reverse kernels. All valid contacts participate independently of DAT truncation. History is detached at correction boundaries. No per-head gradient normalization is used.

The scalar total is not logged. contact_work is the contact term at the logged step. post_fb_rhs_rms_median is a window statistic for the native trial RHS. backprop_fraction counts contributing samples over the logging interval. mesh_rows counts the mesh rows in the logged update.

The reference checks use real frame 900 snapshots from the previous FB500 replay. Run check.py 5 15 in the enjade Python environment for directional finite differences. Run bash checks.sh for compiled VJP comparisons. Final validation replays the fixed sphere and 27 held-out frames for 200 corrections against the previous FB500 weights. The legacy key chain denotes this run in the comparison scripts.
