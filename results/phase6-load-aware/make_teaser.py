"""Generate a Karpathy-style progress + 3D von Mises stress teaser figure for README.md."""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from toporesearch.fem import evaluate
from toporesearch.problems import CASES


def surface(elements):
    faces = np.concatenate([elements[:, ids] for ids in combinations(range(4), 3)])
    _, idx, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    return faces[idx[count == 1]], np.tile(np.arange(len(elements)), 4)[idx[count == 1]]


def plot_3d_stress(ax, npz_path, title, subtitle):
    with np.load(npz_path, allow_pickle=False) as data:
        mask = data["mask"]
        points = data["points"]
        cells = data["cells"]
        vm = data["von_mises"]
    faces, owners = surface(cells)
    stress = vm[owners, :].mean(axis=1)
    vmax = float(np.percentile(stress, 96)) or 1.0
    poly = Poly3DCollection(
        points[faces],
        linewidths=0.12,
        edgecolors=(0.12, 0.16, 0.22, 0.18),
    )
    poly.set_array(np.clip(stress, 0, vmax))
    poly.set_cmap("viridis")
    poly.set_clim(0, vmax)
    ax.add_collection3d(poly)
    for axis, size in zip("xyz", mask.shape):
        getattr(ax, f"set_{axis}lim")(0, size)
    ax.set_box_aspect(mask.shape)
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold", color="#0f172a", pad=2)


def main():
    run_dir = Path("runs/phase6-load-aware/run1/evidence")
    history = json.loads((run_dir / "history.json").read_text())
    ctrl = json.loads(Path("results/phase5-multiload-dev/random_control_dev.json").read_text())
    ctrl_score = ctrl["normalized_mean"]

    fig = plt.figure(figsize=(13.5, 4.6), dpi=220, facecolor="white")
    gs = GridSpec(2, 3, width_ratios=[1.45, 1.0, 1.0], height_ratios=[1.0, 1.0],
                  wspace=0.06, hspace=0.22, left=0.06, right=0.98, top=0.81, bottom=0.13)

    # Left panel: Karpathy-style ratchet progress curve spanning both rows
    ax = fig.add_subplot(gs[:, 0])
    xs = np.arange(len(history))
    ys = np.array([r["score"] for r in history], dtype=float)
    kept_mask = np.array([r["decision"] == "keep" for r in history])
    running_best = np.minimum.accumulate(np.where(kept_mask, ys, np.inf))

    ax.axhline(
        ctrl_score, color="#64748b", linestyle="--", linewidth=1.2, zorder=1,
        label=f"480-solve random control ({ctrl_score:.3f})",
    )
    ax.step(xs, running_best, where="post", color="#187d70", linewidth=2.4, zorder=2,
            label="Running best (kept)")
    ax.scatter(xs[kept_mask], ys[kept_mask], color="#187d70", s=58, zorder=4,
               edgecolors="white", linewidths=1.1)
    ax.scatter(xs[~kept_mask], ys[~kept_mask], color="#a55d4b", marker="x", s=54,
               linewidths=1.8, zorder=4, label="Discarded revision")

    annotations = {
        0: ("exp_000: random", (8, 5)),
        1: ("load_axes prior\n+ Dijkstra bridge", (8, 8)),
        3: ("I-beam / box-beam\n+ BESO", (-78, -26)),
        5: (f"exp_005: {ys[5]:.3f}\n(-17.4%)", (-42, -30)),
    }
    for idx, (text, offset) in annotations.items():
        if idx < len(ys):
            ax.annotate(
                text, (xs[idx], ys[idx]), xytext=offset, textcoords="offset points",
                fontsize=8.2, color="#1e293b", fontweight="semibold" if idx == 5 else "normal",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.8),
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([f"exp_{i}" for i in xs], fontsize=8.5)
    ax.set_ylim(1.50, 1.98)
    ax.set_ylabel("Normalized 0.5 mm compliance (lower is better)", fontsize=9.5, color="#1e293b")
    ax.set_xlabel("Autonomous research revision", fontsize=9.5, color="#1e293b")
    ax.set_title("Autonomous ratchet progress (Phase 6 · run1)", fontsize=10.5,
                 fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=8.2, loc="upper right")

    # Right panels: Real 3D von Mises stress geometries (exp_000 vs exp_005)
    ax_u0 = fig.add_subplot(gs[0, 1], projection="3d")
    plot_3d_stress(
        ax_u0, run_dir / "exp_000" / "cantilever_3d_11" / "best.npz",
        "exp_000 · Uniaxial 3D (random)", "C = 0.01595 N·mm",
    )
    ax_u5 = fig.add_subplot(gs[0, 2], projection="3d")
    m_u5 = json.loads((run_dir / "exp_005" / "cantilever_3d_11" / "best.json").read_text())
    plot_3d_stress(
        ax_u5, run_dir / "exp_005" / "cantilever_3d_11" / "best.npz",
        "exp_005 · Uniaxial 3D (load_axes=[1])", f"C = {m_u5['compliance']:.5f} N·mm",
    )

    ax_b0 = fig.add_subplot(gs[1, 1], projection="3d")
    m_b0 = json.loads((run_dir / "exp_000" / "multi_load_dev_11" / "best.json").read_text())
    plot_3d_stress(
        ax_b0, run_dir / "exp_000" / "multi_load_dev_11" / "best.npz",
        "exp_000 · Biaxial 3D (random)", f"C = {m_b0['compliance']:.5f} N·mm",
    )
    ax_b5 = fig.add_subplot(gs[1, 2], projection="3d")
    m_b5 = json.loads((run_dir / "exp_005" / "multi_load_dev_11" / "best.json").read_text())
    plot_3d_stress(
        ax_b5, run_dir / "exp_005" / "multi_load_dev_11" / "best.npz",
        "exp_005 · Biaxial 3D (load_axes=[1,2])", f"C = {m_b5['compliance']:.5f} N·mm",
    )

    fig.suptitle(
        "TopoResearch — Autonomous Algorithm Discovery for 0.5 mm FEM Structural Optimization",
        fontsize=12.5, fontweight="bold", color="#0f172a", y=0.96,
    )
    out = Path("docs/teaser.png")
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
