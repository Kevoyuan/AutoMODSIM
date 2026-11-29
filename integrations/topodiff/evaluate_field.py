"""Evaluate a separately generated, pre-aligned high-is-solid density field."""

import argparse
import json
import numpy as np
from automodsim.density import project_density
from automodsim.fem import evaluate
from automodsim.problems import CASES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("density_npy")
    args = parser.parse_args()
    case = CASES["cantilever_2d"]
    mask = project_density(case, np.load(args.density_npy, allow_pickle=False))
    print(json.dumps(evaluate(case, mask)[0], indent=2))
