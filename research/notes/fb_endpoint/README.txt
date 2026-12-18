# Frozen endpoint force experiment

Run `bash run.sh` from this directory. Existing completed arms are skipped. All arms start from fb_olddual 300k with new optimizer state and the LR schedule at step 300001. The three arms use the same random seed and scene order. On-policy states evolve independently. Each trains for 6000 updates with batch 8 at 300 Hz. The history correction, multiplier recovery, DAT and forward simulation remain unchanged. The two experimental arms substitute a vector at dx.backward, with frozen pre-step geometry and multipliers. This does not differentiate the line search scalar.

- Training throughput includes scene changes. Hot speed is the median over 100-update intervals excluding both sides of pool changes.
- Cold states use 60 PCG trajectory frames with history reset.
- Warm states use 60 states along the unmodified 300k policy trajectory with restored history.
- Rollout uses identical settled conditions at frame 600 and 15 updates per frame. Rotation at frame 1200 uses trial positions. Each layer uses the unwrapped phase of the planar cross-correlation to the settled mesh. The raw arm failed at frame 1550. Slip is weighted by normal load. Gap is the mean sum of Coulomb dissipation deficits in watts.
- Paired validation contains trial RHS curves on 27 held-out frames.
- GPU force check compares pre-step raw, pre-step projected and post-step removal against FP64 on saved mesh contacts. Plane checks use synthetic inputs.

Ignore aborted/ and raw_invalid/. These contain incomplete diagnostic attempts and were excluded. The latter used an incorrect normal field, fixed before restarting both endpoint arms. No original checkpoints were overwritten.
