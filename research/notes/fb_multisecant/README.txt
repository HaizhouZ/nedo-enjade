# NeDO with an on-policy inverse multisecant teacher

Run bash start.sh to start or resume the 500k run. The GPU guard yields to other compute jobs. Check python status.py and train/train.jsonl. Every 10k steps, save weights and a resumable checkpoint. The pool and teacher memory restart cold. Final checks cover the settled five-layer spin, 27 held-out cases and the fixed 60 trial frames. The scalar MSE is a local teaching signal, not an energy.

## One update

The policy makes one displacement prediction d. Native enjade advances once with FB, hybrid DAT and multiplier recovery. Define F as the negative free-vertex trial RHS. Record the actual trial displacement s and the difference y between post F and the presolve-adjusted old gradient. The old gradient includes the change in contact forces from substituting the old multiplier at post geometry on matched contacts. Unmatched contacts use the native difference. The target residual F_post uses recovered multipliers. This is a secant approximation in the displacement space, not a claim to reconstruct the full primal-dual Jacobian.

[本行含机器路径、环境或外部引用，归档时略去]

Train d toward stopgrad(d - B F_post). The displacement VJP is exactly B F_post for this frozen target. No teacher step is applied to simulation, no backpropagation through the rollout, no line search, no solver labels. Where no column exists, use F_post as a bootstrap VJP. In bootstrap cases the logged half squared teacher norm uses force units, so do not compare to displacement targets. Each sample's entire parameter gradient is normalized before averaging. The policy retains the presolve-corrected NeDO history, independently of the frame-local teacher. The teacher is absent during inference.

## Diagnostics

Run test_teacher.py with the environment from env.sh. Tests check a nonsymmetric linear system against a dense reference, rank deficiency, sample isolation, frame reset and the stop-gradient VJP. secant_rank counts independent columns. secant_coverage is the fraction of squared post residual in the retained Y span. teacher_force_cos is the cosine of the displacement seed with plain F_post. The logged teacher fields and loss describe the reporting batch. Trial RMS and acceptance statistics aggregate the preceding logging window. Low coverage means the fallback outside the span can dominate. Neither these diagnostics nor the teacher loss substitutes for closed-loop validation.
