"""Optional PhysicsNeMo-Mesh CPU backend for measuring a generated volume mesh."""

from importlib.metadata import PackageNotFoundError, version
import numpy as np
from .problems import CASES, mesh


def mesh_measure(points, cells):
    import torch
    from physicsnemo.mesh import Mesh

    geometry = Mesh(
        points=torch.as_tensor(points, dtype=torch.float64, device="cpu"),
        cells=torch.as_tensor(cells, dtype=torch.int64, device="cpu"),
    )
    return float(geometry.cell_areas.sum().item())


def probe():
    result = {"topodiff": "upstream inference unverified; no checkpoint bundled"}
    p = CASES["cantilever_3d"]
    points, cells, _ = mesh(p.domain(), p.spacing)
    try:
        measured = mesh_measure(points, cells)
        if not np.isclose(measured, p.domain().sum() * p.spacing**3):
            raise ValueError("mesh volume disagrees with voxel volume")
        result["physicsnemo"] = {
            "version": version("nvidia-physicsnemo"),
            "device": "cpu",
            "volume_mm3": measured,
        }
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        PackageNotFoundError,
    ) as exc:
        result["physicsnemo"] = f"unavailable: {type(exc).__name__}: {exc}"
    return result
