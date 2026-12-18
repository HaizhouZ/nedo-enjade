"""Run from the nedo-enjade checkout."""

import argparse
import json
from pathlib import Path
from .protocol import CONFIG, read


def main():
    cli = argparse.ArgumentParser(prog="python -m training.nedo_fb")
    commands = cli.add_subparsers(dest="cmd", required=True)
    train = commands.add_parser("train")
    train.add_argument("output", type=Path)
    train.add_argument("--steps", type=int, default=CONFIG.steps)
    train.add_argument(
        "--init-seed",
        type=int,
        help="Network initialization only. The data seed stays fixed.",
    )
    for mode in ("validate", "rotate"):
        parser = commands.add_parser(mode)
        parser.add_argument("weights", type=Path)
        parser.add_argument("output", type=Path)
        if mode == "rotate":
            parser.add_argument("--assets", type=Path, default=Path("data-fb/rotation"))
            parser.add_argument("--frames", type=int, default=600)
    commands.add_parser("inspect").add_argument("weights", type=Path, nargs="?")
    args = cli.parse_args()
    if args.cmd == "inspect":
        data = read(args.weights) if args.weights else {"protocol": CONFIG.metadata()}
        print(
            json.dumps(
                dict(
                    step=data.get("step"),
                    init_seed=data.get("init_seed", CONFIG.seed),
                    protocol=data["protocol"],
                ),
                indent=2,
            )
        )
        return
    if args.cmd != "train":
        read(args.weights)
        if args.cmd != "validate" and args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(exist_ok=True, parents=True)
    from . import fb

    print(CONFIG.version, flush=True)
    with fb.gpu.stream(
        fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)
    ):
        if args.cmd == "train":
            from .train import train

            train(args.output, args.steps, args.init_seed)
        elif args.cmd == "validate":
            from .validate import evaluate

            for seed in (317, 7421, 2511):
                path = (
                    args.output
                    if seed == 317
                    else args.output.parent / f"seed{seed}" / args.output.name
                )
                if not path.exists():
                    evaluate(args.weights, path, seed=seed)
                else:
                    old = json.loads(path.read_text())
                    if (
                        old["seed"] != seed
                        or old["step"] != read(args.weights)["step"]
                        or old["model"] != CONFIG.probe
                    ):
                        raise ValueError(f"mismatched validation output: {path}")
        else:
            from .rotate import rotate

            rotate(args.weights, args.output, args.assets, args.frames)


if __name__ == "__main__":
    main()
