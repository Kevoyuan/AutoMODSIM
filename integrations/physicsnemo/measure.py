"""Cross-check an archived FEM geometry using PhysicsNeMo-Mesh on CPU."""

import argparse
import numpy as np
from automodsim.optional import mesh_measure

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_npz")
    args = parser.parse_args()
    with np.load(args.artifact_npz, allow_pickle=False) as result:
        print(mesh_measure(result["points"], result["cells"]))
