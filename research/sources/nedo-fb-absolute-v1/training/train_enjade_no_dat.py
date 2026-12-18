"""Run NeDO cloth training with enjade collision detection and FB contact."""

from training.benchmark_enjade_batch import main


if __name__ == "__main__":
    main(direct_cloth_training=True)
