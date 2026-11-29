"""Bridge from a registered 2D generator field to the CPU evaluator."""

import numpy as np


def project_density(problem, values):
    """Project an aligned high-is-solid field to a pad-preserving binary design."""
    field = np.asarray(values, dtype=float)
    if (
        len(problem.shape) != 2
        or field.shape != problem.shape
        or not np.isfinite(field).all()
    ):
        raise ValueError(
            "expected a finite, physically aligned 2D field on the benchmark grid"
        )
    mask = problem.pads()
    available = np.flatnonzero(problem.domain() & ~mask)
    remaining = int(problem.domain().sum() * problem.fraction) - int(mask.sum())
    order = np.argsort(-field.ravel()[available], kind="stable")
    mask.ravel()[available[order[:remaining]]] = True
    from .problems import validate

    return validate(problem, mask)
