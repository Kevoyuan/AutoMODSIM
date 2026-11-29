"""Independently replay a saved binary geometry in the named benchmark."""

import argparse
import json
import numpy as np
from automodsim.problems import CASES
from automodsim.fem import evaluate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("npz")
    args = parser.parse_args()
    with np.load(args.npz, allow_pickle=False) as data:
        metrics, _ = evaluate(CASES[args.case], data["mask"])
    print(json.dumps(metrics, indent=2))
