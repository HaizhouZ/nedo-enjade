import json, sys, pathlib

for arm in sys.argv[1:]:
    p = pathlib.Path(arm, "run/train.jsonl")
    if not p.exists():
        continue
    logs = [json.loads(l) for l in p.open() if l.endswith("\n")]
    print(
        arm,
        "step rate source peakGB accepted geomFail fracDown merit_p50 merit_mean force_p50 force_p90 g_norm V_norm skip",
    )
    for row in logs[-14:]:
        print(
            " ".join(
                f"{t:.3g}" if isinstance(t, float) else str(t)
                for t in [
                    row.get(k)
                    for k in "step steps_per_s source torch_peak_GiB accepted_fraction geometry_failure_fraction descent_fraction merit_median merit_mean force_rms_N_median force_rms_N_p90 grad_norm readout_norm skipped_updates".split()
                ]
            )
        )
