"""Export numerical SMPL data from trusted, locally licensed model pickles."""
import argparse
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for gender in ("female", "male"):
        name = f"SMPL_{gender.upper()}.pkl"
        path = args.source / name
        if not path.is_file():
            path = args.source / (" " + name)
        with path.open("rb") as handle:
            model = pickle.load(handle, encoding="latin1")
        arrays = {key: np.asarray(model[key]) for key in
                  ("v_template", "shapedirs", "posedirs", "weights", "f", "kintree_table")}
        arrays["J_regressor"] = model["J_regressor"].toarray()
        np.savez(args.output / f"{gender}.npz", **arrays)


if __name__ == "__main__":
    main()
