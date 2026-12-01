"""Plot accepted geometry, solver fields and budget use from archived evidence."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from itertools import combinations
from .problems import CASES


def surface(elements):
    faces = np.concatenate([elements[:, ids] for ids in combinations(range(4), 3)])
    keys, idx, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[idx[count == 1]], np.tile(np.arange(len(elements)), 4)[idx[count == 1]]


def render(out):
    history = json.loads((out / "history.json").read_text())
    winner = json.loads((out / "summary.json").read_text())["winner"]
    folder = out / winner / "cantilever_3d_11"
    with np.load(folder / "best.npz") as data:
        mask, points, elements = data["mask"], data["points"], data["cells"]
        faces, owners = surface(elements)
        displacement = np.linalg.norm(data["displacement"][:, :, 0], axis=1)[
            faces
        ].mean(axis=1)
        stress = data["von_mises"][owners, 0]
    fig = plt.figure(figsize=(13, 7), layout="constrained")
    for i, title in enumerate(
        (
            "Original domain",
            "Accepted design",
            "Evaluated tetrahedra · surface",
            "Displacement magnitude · mm",
            "Von Mises stress · MPa",
        )
    ):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        ax.set_title(title, fontsize=10)
        if i < 2:
            ax.voxels(
                CASES["cantilever_3d"].domain() if i == 0 else mask,
                facecolors="#408080",
                edgecolor="white",
                linewidth=0.25,
            )
        else:
            field = displacement if i == 3 else stress
            poly = Poly3DCollection(
                points[faces],
                linewidths=0.3 if i == 2 else 0,
                edgecolors="#334455" if i == 2 else "none",
            )
            if i == 2:
                poly.set_facecolor("#cbdcdd")
            else:
                poly.set_array(field)
                poly.set_cmap("viridis" if i == 3 else "inferno")
                fig.colorbar(poly, ax=ax, shrink=0.65)
            ax.add_collection3d(poly)
        for axis, size in zip("xyz", mask.shape):
            getattr(ax, "set_" + axis + "lim")(0, size)
        ax.set_box_aspect(mask.shape)
        ax.set_axis_off()
    panel = fig.add_subplot(2, 3, 6)
    trace = json.loads((folder / "trace.json").read_text())
    y = [r.get("compliance", np.nan) if r["feasible"] else np.nan for r in trace]
    panel.plot(np.arange(1, len(y) + 1), np.fmin.accumulate(y), marker="o")
    panel.set(
        xlabel="Proposal",
        ylabel="Best compliance (N mm)",
        title="Winning search · 3D, seed 11",
    )
    fig.savefig(out / "fields.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    x = np.arange(len(history))
    scores = [r["score"] if r["score"] is not None else np.nan for r in history]
    colors = ["#187d70" if r["decision"] == "keep" else "#a55d4b" for r in history]
    axes[0].bar(x, scores, color=colors)
    axes[0].set_xticks(x, [r["strategy"] for r in history], rotation=30, ha="right")
    axes[0].set(ylabel="Normalized compliance", title="Green kept · brown discarded")
    axes[1].step(x, np.fmin.accumulate(scores), where="post", color="#187d70")
    axes[1].set(
        xlabel="Experiment",
        ylabel="Best normalized compliance",
        title="Accepted algorithm",
    )
    axes[2].bar(x, [r["cumulative_fem"] for r in history])
    axes[2].set(
        xlabel="Experiment", ylabel="Cumulative FEM calls", title="Development cost"
    )
    fig.savefig(out / "research.png", dpi=145)
    plt.close(fig)
    return [str(out / "fields.png"), str(out / "research.png")]
