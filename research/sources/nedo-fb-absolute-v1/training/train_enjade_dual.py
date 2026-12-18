"""Train NeDO in enjade's native dual-state cloth timestep."""

from training.benchmark_enjade_batch import main


if __name__ == "__main__":
    main(direct_cloth_training=True, native_dual_default=True)
