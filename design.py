"""Mutable strategy. Return a JSON-compatible binary mask from propose()."""
import numpy as np


def propose(spec, trial, incumbent):
    y, x = np.indices((spec["ny"], spec["nx"]))
    distance = np.abs(y + 0.5 - spec["ny"] / 2)
    # Trial zero is a uniform centered beam. Subsequent trials taper toward the tip.
    slopes = (0.0, 0.5, 1.0, 0.5, 1.5, -0.5)
    slope = slopes[trial % len(slopes)]
    position = 1 - 2 * (x + 0.5) / spec["nx"]
    priority = distance / np.maximum(0.25, 1 + slope * position)
    order = np.argsort(priority.ravel(), kind="stable")
    mask = np.zeros(priority.size, dtype=int)
    mask[order[:spec["solid_cells"]]] = 1
    return mask.reshape(priority.shape).tolist()


def propose_design(request):
    """Algorithm-research entry point. The controller owns the FEM call budget."""
    from automodsim.strategies import next_candidate
    return next_candidate(request, "random")
