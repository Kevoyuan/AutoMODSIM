"""Generate publication-quality README and technical report figures directly from archived JSON data."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

# Cohesive palette harmonizing with docs/teaser.png
SLATE_900 = "#0f172a"
SLATE_700 = "#334155"
SLATE_500 = "#64748b"
SLATE_300 = "#cbd5e1"
SLATE_50 = "#f8fafc"

TEAL = "#187d70"
TEAL_LIGHT = "#e6f4f1"
BLUE = "#2563eb"
BLUE_LIGHT = "#eff6ff"
AMBER = "#d97706"
AMBER_LIGHT = "#fffbeb"
ROSE = "#be123c"
ROSE_LIGHT = "#fff1f2"
GRAY = "#94a3b8"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": SLATE_300,
            "axes.linewidth": 0.9,
            "xtick.color": SLATE_700,
            "ytick.color": SLATE_700,
            "text.color": SLATE_900,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = SLATE_900,
    lw: float = 1.4,
    title_size: float = 9.5,
    body_size: float = 8.0,
    pad: float = 0.010,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.016",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.69,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        body,
        ha="center",
        va="center",
        fontsize=body_size,
        color=SLATE_700,
        linespacing=1.28,
        zorder=4,
    )


def add_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = SLATE_500,
    rad: float = 0.0,
    lw: float = 1.5,
    ls: str = "-",
) -> None:
    arrow = patches.FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arrow)


def make_architecture_figure() -> Path:
    fig, ax = plt.subplots(figsize=(13.4, 5.8), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.958,
        "TopoResearch Architecture — Closed-Loop Autonomous Algorithm Discovery",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=SLATE_900,
    )
    ax.text(
        0.5,
        0.914,
        "Strict separation between mutable algorithm code (design.py), protected CPU FEM physics, and independent verification",
        ha="center",
        va="center",
        fontsize=9.2,
        color=SLATE_500,
    )

    # Outer Loop container (left)
    outer_bg = patches.FancyBboxPatch(
        (0.025, 0.260),
        0.435,
        0.602,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=TEAL_LIGHT,
        edgecolor=TEAL,
        linewidth=1.5,
        alpha=0.55,
        zorder=1,
    )
    ax.add_patch(outer_bg)
    ax.text(
        0.042,
        0.840,
        "OUTER LOOP · Algorithm Discovery & Ratchet",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=TEAL,
        zorder=2,
    )

    # Inner Loop container (right)
    inner_bg = patches.FancyBboxPatch(
        (0.530, 0.260),
        0.445,
        0.602,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        linewidth=1.5,
        alpha=0.55,
        zorder=1,
    )
    ax.add_patch(inner_bg)
    ax.text(
        0.547,
        0.840,
        "INNER LOOP · Protected Physical Evaluation (B FEM Calls)",
        ha="left",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=BLUE,
        zorder=2,
    )

    # Bottom Audit strip
    audit_bg = patches.FancyBboxPatch(
        (0.025, 0.032),
        0.950,
        0.168,
        boxstyle="round,pad=0.010,rounding_size=0.020",
        facecolor=SLATE_50,
        edgecolor=SLATE_300,
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(audit_bg)
    ax.text(
        0.042,
        0.178,
        "INDEPENDENT AUDIT, CONTROLS & GENERALIZATION LAYER",
        ha="left",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=SLATE_700,
        zorder=2,
    )

    # Outer Loop boxes
    add_box(
        ax,
        0.048,
        0.635,
        0.390,
        0.160,
        "Research Brief & Outer Editor",
        "program.md + history.json + evidence.json\nLLM Agent (API / Codex / Exchange) or Non-LLM Genome Search",
        fc="white",
        ec=TEAL,
        title_color=TEAL,
    )
    add_box(
        ax,
        0.048,
        0.460,
        0.390,
        0.122,
        "Mutable Strategy: design.py",
        "Only agent-editable file · propose_design(request) → binary mask\nReads domain, pads, target, load_axes, bc_type & best['energy']",
        fc="#fff7ed",
        ec=AMBER,
        title_color="#9a3412",
        lw=1.6,
    )
    add_box(
        ax,
        0.048,
        0.282,
        0.390,
        0.128,
        "Ratchet Controller (engine.py)",
        "SHA-256 protected-file check · Keep iff 100% feasible & Δ < -1e-9\nRollback otherwise · Archives accepted.py, results.tsv & manifest.json",
        fc="white",
        ec=TEAL,
        title_color=TEAL,
    )

    # Inner Loop boxes
    add_box(
        ax,
        0.553,
        0.635,
        0.400,
        0.160,
        "Isolated Proposal Worker (worker.py)",
        "Default: --sandbox process (python -I) · Optional: --sandbox docker\nNetwork-disabled, read-only, non-root, fail-closed container",
        fc="white",
        ec=BLUE,
        title_color=BLUE,
    )
    add_box(
        ax,
        0.553,
        0.460,
        0.400,
        0.122,
        "Geometry Feasibility Gate (problems.py)",
        "Verifies support/load pads, single 4/6-face connectivity, volume ≤ f_max\nInvalid masks consume 1 proposal and 0 FEM solves",
        fc="white",
        ec=BLUE,
        title_color=BLUE,
    )
    add_box(
        ax,
        0.553,
        0.282,
        0.400,
        0.128,
        "Protected CPU P1 FEM Solver (fem.py)",
        "Freudenthal P1 linear elasticity · 0.5 mm refinement (--refinement 2)\nReturns scalar compliance C and cell strain energy for next step",
        fc="white",
        ec=BLUE,
        title_color=BLUE,
    )

    # Audit layer 3 cleanly spaced sub-boxes
    add_box(
        ax,
        0.045,
        0.050,
        0.278,
        0.098,
        "Cross-Solver Verification",
        "Independent scikit-fem P1 & Q1 hexahedra\nMax P1 rel. err ≤ 4.45 × 10⁻¹²",
        fc="white",
        ec=SLATE_300,
        title_size=8.8,
        body_size=7.6,
        pad=0.008,
    )
    add_box(
        ax,
        0.361,
        0.050,
        0.278,
        0.098,
        "Non-LLM & Classical Controls",
        "Reference BESO, GeneralSIMP, Parametric Search\nMatched-budget Evolution & Random Genome",
        fc="white",
        ec=SLATE_300,
        title_size=8.8,
        body_size=7.6,
        pad=0.008,
    )
    add_box(
        ax,
        0.677,
        0.050,
        0.278,
        0.098,
        "Multi-BC Held-Out Transfer",
        "Cantilevers, L-brackets, Holed Domains,\nSimply-Supported Bridges & Mounting Brackets",
        fc="white",
        ec=SLATE_300,
        title_size=8.8,
        body_size=7.6,
        pad=0.008,
    )

    # Arrows inside Outer Loop
    add_arrow(ax, (0.243, 0.625), (0.243, 0.592), color=TEAL)
    ax.text(0.256, 0.609, "edits", fontsize=7.6, color=TEAL, va="center")
    add_arrow(ax, (0.042, 0.346), (0.042, 0.715), color=TEAL, rad=-0.26, ls="--")
    ax.text(
        0.009,
        0.530,
        "keep / rollback\n+ evidence",
        fontsize=7.4,
        color=TEAL,
        ha="center",
        va="center",
        rotation=90,
    )

    # Cross-loop arrows with clean pill labels
    add_arrow(ax, (0.448, 0.528), (0.543, 0.708), color=AMBER, lw=1.7)
    ax.text(
        0.495,
        0.620,
        "candidate\ndesign.py",
        fontsize=7.4,
        fontweight="bold",
        color="#9a3412",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=AMBER, lw=0.8),
        zorder=6,
    )

    add_arrow(ax, (0.543, 0.346), (0.448, 0.346), color=BLUE, lw=1.7)
    ax.text(
        0.495,
        0.388,
        "dev score\n& traces",
        fontsize=7.4,
        fontweight="bold",
        color=BLUE,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=BLUE, lw=0.8),
        zorder=6,
    )

    # Arrows inside Inner Loop
    add_arrow(ax, (0.753, 0.625), (0.753, 0.592), color=BLUE)
    ax.text(0.766, 0.609, "mask", fontsize=7.6, color=BLUE, va="center")
    add_arrow(ax, (0.753, 0.450), (0.753, 0.420), color=BLUE)
    ax.text(0.766, 0.435, "feasible", fontsize=7.6, color=BLUE, va="center")

    # Inner feedback loop
    add_arrow(ax, (0.960, 0.346), (0.960, 0.715), color=BLUE, rad=0.25, ls="--")
    ax.text(
        0.992,
        0.530,
        "best['energy']\nfeedback (×B)",
        fontsize=7.4,
        color=BLUE,
        ha="center",
        va="center",
        rotation=270,
    )

    # Downward arrow from Ratchet to Audit strip
    add_arrow(ax, (0.243, 0.272), (0.243, 0.204), color=SLATE_500, lw=1.5)
    ax.text(0.256, 0.236, "frozen accepted.py", fontsize=7.6, color=SLATE_700, va="center")

    out = OUT_DIR / "architecture.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    return out


def make_phase8_baselines_figure() -> Path:
    data = json.loads((ROOT / "results/phase8-controls/summary.json").read_text())
    episodes = data["episodes"]
    max_err = data["max_skfem_p1_relative_error"]

    cases = [
        ("rectangle_z", "Rectangle (z)"),
        ("rectangle_yz", "Rectangle (y, z)"),
        ("bracket_z", "L-Bracket (z)"),
        ("bracket_yz", "L-Bracket (y, z)"),
        ("holed_cantilever_z", "Holed Cantilever (z)"),
    ]
    methods = [
        ("phase6", "phase6 (LLM)", TEAL),
        ("general_simp", "general_simp", BLUE),
        ("hybrid", "hybrid", AMBER),
        ("parametric_search", "parametric_search", GRAY),
    ]

    lookup = {(e["case"], e["strategy"]): e for e in episodes}

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.7), dpi=240, sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.75, bottom=0.13, left=0.16, right=0.97)

    metrics = [
        ("internal_p1_r2", "Internal P1 Tetrahedra (0.5 mm)", axes[0]),
        ("skfem_q1_r2", "Independent scikit-fem Q1 Hexahedra (0.5 mm)", axes[1]),
    ]

    y_base = np.arange(len(cases))[::-1]
    offsets = [0.27, 0.09, -0.09, -0.27]
    bar_h = 0.165

    for metric_key, panel_title, ax in metrics:
        ax.axvline(0.0, color=SLATE_900, linewidth=1.15, linestyle="--", zorder=3)
        ax.axvspan(-33, 0, color=TEAL_LIGHT, alpha=0.35, zorder=0)

        for (m_key, m_label, color), dy in zip(methods, offsets):
            vals = []
            incomplete = []
            for c_key, _ in cases:
                ref = lookup[(c_key, "reference_beso")][metric_key]
                ep = lookup[(c_key, m_key)]
                pct = (ep[metric_key] - ref) / ref * 100.0
                vals.append(pct)
                incomplete.append(not ep.get("complete", True))

            ys = y_base + dy
            bars = ax.barh(
                ys,
                vals,
                height=bar_h,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label=m_label,
                zorder=4,
            )
            for bar, v, inc in zip(bars, vals, incomplete):
                if inc:
                    bar.set_hatch("///")
                    bar.set_edgecolor(SLATE_700)
                if m_key == "phase6" or (m_key == "general_simp" and v < -8):
                    ha = "right" if v < 0 else "left"
                    dx = -0.8 if v < 0 else 0.8
                    ax.text(
                        v + dx,
                        bar.get_y() + bar.get_height() / 2,
                        f"{v:+.1f}%",
                        va="center",
                        ha=ha,
                        fontsize=7.6,
                        fontweight="bold" if m_key == "phase6" else "normal",
                        color=TEAL if m_key == "phase6" else BLUE,
                        zorder=5,
                    )

        ax.set_title(panel_title, fontsize=10.5, fontweight="bold", color=SLATE_900, pad=10)
        ax.set_xlabel("% compliance change vs. reference_beso (negative = stiffer / better)", fontsize=8.8)
        ax.set_xlim(-32, 53)
        ax.set_ylim(-0.62, 4.78)
        ax.grid(axis="x", linestyle=":", alpha=0.5, color=SLATE_300, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            -30.5,
            4.55,
            "← Better than reference_beso",
            fontsize=7.8,
            color=TEAL,
            fontweight="bold",
            ha="left",
            va="center",
        )
        ax.text(
            2.0,
            4.55,
            "Worse than reference_beso →",
            fontsize=7.8,
            color=SLATE_500,
            ha="left",
            va="center",
        )

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels([label for _, label in cases], fontsize=9.5, fontweight="bold")

    # Annotate honest Q1 reversal on rectangle_yz
    axes[1].annotate(
        "Q1 reversal: general_simp\nedges phase6 (-10.4% vs -9.8%)",
        xy=(-10.4, y_base[1] + 0.09),
        xytext=(10.0, y_base[1] + 0.25),
        fontsize=7.7,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0),
        zorder=6,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.875),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_300,
        fontsize=8.8,
    )

    fig.suptitle(
        "Phase 8 Benchmark — Matched 24-FEM-Call Comparison Across 5 Geometries",
        fontsize=12.8,
        fontweight="bold",
        color=SLATE_900,
        y=0.972,
    )
    fig.text(
        0.5,
        0.916,
        f"Normalized to reference_beso (= 0%) · Max internal vs. scikit-fem P1 discrepancy: {max_err:.2e} · Hatched bar = hybrid incomplete (17/24 calls)",
        ha="center",
        fontsize=8.6,
        color=SLATE_500,
    )

    out = OUT_DIR / "phase8_baselines.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    return out


def make_ablation_figure() -> Path:
    data = json.loads((ROOT / "results/phase9-ablation/summary.json").read_text())
    ablation = data["ablation"]
    max_err = data["max_skfem_p1_relative_error"]
    lookup = {(r["case"], r["variant"]): r for r in ablation}

    fig = plt.figure(figsize=(13.8, 5.8), dpi=240)
    gs = GridSpec(
        1,
        3,
        width_ratios=[1.15, 1.15, 1.12],
        wspace=0.28,
        left=0.06,
        right=0.98,
        top=0.71,
        bottom=0.13,
    )

    variants = [
        ("random", "random", GRAY, ":", "o"),
        ("ai_prior_only", "ai_prior_only (no BESO)", AMBER, "--", "s"),
        ("reference_beso", "reference_beso (no AI prior)", SLATE_700, "-.", "^"),
        ("ai_prior_plus_ref_beso", "ai_prior + ref_beso", BLUE, "-", "D"),
        ("full_phase6", "full_phase6", TEAL, "-", "o"),
    ]
    x_pos = np.array([0, 1, 2])
    x_labels = ["Call 1\n(Init)", "Call 24\n(Budget)", "Call 100\n(High Budget)"]

    # Panel A: Rectangular cantilever (Prior-dominated)
    ax_a = fig.add_subplot(gs[0, 0])
    for v_key, v_label, color, ls, marker in variants:
        row = lookup[("rectangle_z", v_key)]
        ys = [
            row["audited_checkpoints"]["1"]["internal_p1_r2"],
            row["audited_checkpoints"]["24"]["internal_p1_r2"],
            row["audited_checkpoints"]["100"]["internal_p1_r2"],
        ]
        lw = 2.4 if v_key in ("full_phase6", "ai_prior_only") else 1.7
        ax_a.plot(x_pos, ys, label=v_label, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)

    ax_a.annotate(
        "Prior captures ~98% of gain\non Call 1 (0.02890)",
        xy=(0, 0.028895),
        xytext=(0.35, 0.041),
        fontsize=8.0,
        fontweight="bold",
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.26", fc=AMBER_LIGHT, ec=AMBER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1),
    )
    ax_a.set_title("A. Rectangular Cantilever (rectangle_z)\nPrior-Dominated Regime", fontsize=9.8, fontweight="bold", pad=10)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_labels, fontsize=8.5)
    ax_a.set_ylabel("Audited 0.5 mm P1 compliance (↓ better)", fontsize=8.8)
    ax_a.set_ylim(0.026, 0.058)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5, color=SLATE_300)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # Panel B: Holed cantilever (Feedback-driven)
    ax_b = fig.add_subplot(gs[0, 1])
    for v_key, v_label, color, ls, marker in variants:
        row = lookup[("holed_cantilever_z", v_key)]
        ys = [
            row["audited_checkpoints"]["1"]["internal_p1_r2"],
            row["audited_checkpoints"]["24"]["internal_p1_r2"],
            row["audited_checkpoints"]["100"]["internal_p1_r2"],
        ]
        lw = 2.4 if v_key in ("full_phase6", "ai_prior_only") else 1.7
        ax_b.plot(x_pos, ys, color=color, linestyle=ls, marker=marker, linewidth=lw, markersize=6)

    ax_b.annotate(
        "ai_prior_only stalls\n(0.0828 @ Call 100)",
        xy=(2, 0.082798),
        xytext=(0.95, 0.145),
        fontsize=7.9,
        fontweight="bold",
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.24", fc=AMBER_LIGHT, ec=AMBER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1),
    )
    ax_b.annotate(
        "BESO feedback drives\n-41.8% gain (0.1085 → 0.0631)",
        xy=(1, 0.063857),
        xytext=(0.38, 0.228),
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.26", fc=TEAL_LIGHT, ec=TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1, connectionstyle="arc3,rad=0.14"),
    )
    ax_b.set_title("B. Holed Domain (holed_cantilever_z)\nFeedback-Driven Regime", fontsize=9.8, fontweight="bold", pad=10)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels, fontsize=8.5)
    ax_b.set_ylim(0.050, 0.295)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5, color=SLATE_300)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # Panel C: Stagnation diagnosis (Unique vs Duplicate proposals out of 100 FEM calls)
    ax_c = fig.add_subplot(gs[0, 2])
    case_order = [
        ("rectangle_z", "Rect (z)"),
        ("rectangle_yz", "Rect (y,z)"),
        ("bracket_z", "Bracket (z)"),
        ("bracket_yz", "Bracket (y,z)"),
        ("holed_cantilever_z", "Holed (z)"),
    ]
    ys = np.arange(len(case_order))[::-1]
    h = 0.34

    p6_uniq = [lookup[(c, "full_phase6")]["unique_masks_evaluated"] for c, _ in case_order]
    p6_dup = [lookup[(c, "full_phase6")]["duplicate_proposals"] for c, _ in case_order]
    rb_uniq = [lookup[(c, "reference_beso")]["unique_masks_evaluated"] for c, _ in case_order]
    rb_dup = [lookup[(c, "reference_beso")]["duplicate_proposals"] for c, _ in case_order]

    ax_c.barh(ys + h / 2, p6_uniq, height=h, color=TEAL, label="Unique (phase6)")
    ax_c.barh(ys + h / 2, p6_dup, left=p6_uniq, height=h, color="#fca5a5", edgecolor="white", label="Duplicate")
    ax_c.barh(ys - h / 2, rb_uniq, height=h, color=SLATE_500, alpha=0.78, label="Unique (ref_beso)")
    ax_c.barh(ys - h / 2, rb_dup, left=rb_uniq, height=h, color="#fecaca", alpha=0.72, edgecolor="white")

    for y, u, d in zip(ys + h / 2, p6_uniq, p6_dup):
        if d >= 15:
            ax_c.text(u + d / 2, y, f"{d} dup", ha="center", va="center", fontsize=7.2, fontweight="bold", color=ROSE)
        ax_c.text(u / 2, y, f"{u}", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")

    for y, u, d in zip(ys - h / 2, rb_uniq, rb_dup):
        ax_c.text(u / 2, y, f"{u}", ha="center", va="center", fontsize=7.0, color="white")

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([lbl for _, lbl in case_order], fontsize=8.5)
    ax_c.set_xlim(0, 105)
    ax_c.set_xlabel("Proposals across 100 FEM calls (top: phase6, bottom: ref_beso)", fontsize=8.0)
    ax_c.set_title("C. High-Budget Stagnation\nDuplicate Proposal Rate (/100 Calls)", fontsize=9.8, fontweight="bold", pad=10)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Clean non-overlapping legends positioned between subtitle (0.91) and subplot titles (0.76)
    handles_ab, labels_ab = ax_a.get_legend_handles_labels()
    fig.legend(
        handles_ab,
        labels_ab,
        loc="upper center",
        bbox_to_anchor=(0.35, 0.885),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_300,
        fontsize=8.0,
    )
    handles_c, labels_c = ax_c.get_legend_handles_labels()
    fig.legend(
        handles_c,
        labels_c,
        loc="upper center",
        bbox_to_anchor=(0.83, 0.885),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_300,
        fontsize=7.6,
    )

    fig.suptitle(
        "Phase 9 Ablation — Initialization vs. Feedback Optimization & Stagnation Diagnosis",
        fontsize=12.6,
        fontweight="bold",
        color=SLATE_900,
        y=0.972,
    )
    fig.text(
        0.5,
        0.918,
        f"3,000 ablation FEM calls (6 variants × 5 geometries × 100 calls) · Max internal vs. scikit-fem P1 discrepancy: {max_err:.2e}",
        ha="center",
        fontsize=8.6,
        color=SLATE_500,
    )

    out = OUT_DIR / "ablation_regime_split.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    return out


def make_outer_loop_figure() -> Path:
    data = json.loads((ROOT / "results/phase9-outer-loop/summary.json").read_text())
    trajs = data["trajectories"]
    heldout = data["heldout_evaluation"]
    max_err = data["max_skfem_p1_relative_error"]

    fig = plt.figure(figsize=(13.8, 5.8), dpi=240)
    gs = GridSpec(
        1,
        2,
        width_ratios=[1.05, 1.32],
        wspace=0.23,
        left=0.06,
        right=0.98,
        top=0.73,
        bottom=0.14,
    )

    # Panel A: Dev Gain (%) vs Wall-Clock Time (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    fam_style = {
        "llm_codex": (TEAL, "o", "LLM Codex (gpt-6.2-sol)"),
        "non_llm_random": (BLUE, "s", "Non-LLM Random Genome"),
        "non_llm_evolution": (AMBER, "^", "Non-LLM Evolution Genome"),
    }

    seen_fams = set()
    offsets = {
        "llm_codex_run2": (-10, -22, "right"),
        "llm_codex_run1": (-10, -24, "right"),
        "non_llm_random_run1": (10, 12, "left"),
        "non_llm_random_run2": (-4, -26, "left"),
        "non_llm_evolution_run1": (10, 14, "left"),
        "non_llm_evolution_run2": (10, 4, "left"),
    }

    for t in trajs:
        fam = t["family"]
        color, marker, label = fam_style[fam]
        lbl = label if fam not in seen_fams else None
        seen_fams.add(fam)
        x = t["total_runtime_seconds"]
        y = t["improvement_vs_baseline_pct"]
        ax1.scatter(x, y, color=color, marker=marker, s=110, edgecolors="white", linewidths=1.2, zorder=5, label=lbl)

        dx, dy, ha = offsets[t["trajectory"]]
        short_name = t["trajectory"].replace("non_llm_", "").replace("llm_", "")
        tok_str = f", {t['total_tokens_used']//1000}k tok" if t["total_tokens_used"] > 0 else ""
        ax1.annotate(
            f"{short_name}\n+{y:.2f}% · {x:.0f}s{tok_str}",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color=SLATE_900,
            fontweight="bold" if t["trajectory"] == "llm_codex_run2" else "normal",
            ha=ha,
            arrowprops=dict(arrowstyle="-", color=SLATE_300, lw=0.8),
            zorder=6,
        )

    # Mean wall-clock ratio callout
    llm_mean_t = np.mean([t["total_runtime_seconds"] for t in trajs if t["family"] == "llm_codex"])
    non_llm_mean_t = np.mean([t["total_runtime_seconds"] for t in trajs if t["family"] != "llm_codex"])
    ratio = llm_mean_t / non_llm_mean_t
    ax1.annotate(
        "",
        xy=(llm_mean_t, 1.05),
        xytext=(non_llm_mean_t, 1.05),
        arrowprops=dict(arrowstyle="<->", color=ROSE, lw=1.6),
    )
    ax1.text(
        np.sqrt(llm_mean_t * non_llm_mean_t) * 1.18,
        1.48,
        f"~{ratio:.1f}× mean wall time\n({llm_mean_t:.0f} s vs. {non_llm_mean_t:.0f} s)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=ROSE,
        bbox=dict(boxstyle="round,pad=0.25", fc=ROSE_LIGHT, ec=ROSE, lw=0.9),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(18, 1050)
    ax1.set_ylim(-0.8, 8.6)
    ax1.set_xlabel("Total development wall-clock time (seconds, log scale)", fontsize=8.8)
    ax1.set_ylabel("Dev improvement vs. reference_beso (%, ↑ better)", fontsize=8.8)
    ax1.set_title("A. Development Gain vs. Cost (144 FEM Calls)", fontsize=10.2, fontweight="bold", pad=10)
    ax1.grid(True, which="major", linestyle=":", alpha=0.5, color=SLATE_300)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Blind Held-Out Transfer (Individual Runs + Family Means + Phase 6 Overfit)
    ax2 = fig.add_subplot(gs[0, 1])
    by_case: dict[str, dict[str, float]] = {}
    for h in heldout:
        by_case.setdefault(h["case"], {})[h["strategy"]] = h["internal_p1_r2"]

    case_specs = [
        ("bridge_heldout_long", "Bridge (Long)\nsimply_supported"),
        ("bridge_heldout_deep", "Bridge (Deep)\nsimply_supported"),
        ("mount_heldout_biaxial", "Mount (Biaxial)\nmounting_bracket"),
    ]
    xs = np.arange(len(case_specs))

    ax2.axhline(0.0, color=SLATE_900, linewidth=1.2, linestyle="--", zorder=2)
    ax2.axhspan(-12, 0, color=TEAL_LIGHT, alpha=0.32, zorder=0)
    ax2.axhspan(0, 27, color=ROSE_LIGHT, alpha=0.22, zorder=0)

    fam_groups = [
        ("LLM Codex", ["llm_codex_run1", "llm_codex_run2"], TEAL, -0.22, "o"),
        ("Non-LLM Random", ["non_llm_random_run1", "non_llm_random_run2"], BLUE, 0.0, "s"),
        ("Non-LLM Evolution", ["non_llm_evolution_run1", "non_llm_evolution_run2"], AMBER, 0.22, "^"),
    ]

    for fam_label, members, color, dx, marker in fam_groups:
        for idx, (c_key, _) in enumerate(case_specs):
            ref = by_case[c_key]["reference_beso"]
            deltas = [(by_case[c_key][m] - ref) / ref * 100.0 for m in members]
            ax2.plot([idx + dx, idx + dx], [min(deltas), max(deltas)], color=color, linewidth=1.8, alpha=0.55, zorder=3)
            for d in deltas:
                ax2.scatter(
                    idx + dx,
                    d,
                    color=color,
                    marker=marker,
                    s=54,
                    alpha=0.92,
                    edgecolors="white",
                    linewidths=0.8,
                    zorder=5,
                )
            ax2.scatter(
                idx + dx,
                np.mean(deltas),
                color="white",
                edgecolors=color,
                marker="D",
                s=76,
                linewidths=2.0,
                zorder=6,
                label=f"{fam_label} (mean ◇)" if idx == 0 else None,
            )

    p6_deltas = []
    for idx, (c_key, _) in enumerate(case_specs):
        ref = by_case[c_key]["reference_beso"]
        p6_deltas.append((by_case[c_key]["phase6_cantilever_transfer"] - ref) / ref * 100.0)
    ax2.scatter(
        xs + 0.35,
        p6_deltas,
        color=ROSE,
        marker="X",
        s=95,
        edgecolors="white",
        linewidths=0.8,
        zorder=6,
        label="phase6 cantilever prior (transfer)",
    )

    # Clean, non-overlapping annotations on Panel B
    ax2.annotate(
        "Cantilever prior\noverfits (+23.0%)",
        xy=(0.35, p6_deltas[0]),
        xytext=(0.76, 20.8),
        fontsize=7.8,
        fontweight="bold",
        color=ROSE,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=ROSE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.1),
        zorder=7,
    )
    c2_long = (
        (by_case["bridge_heldout_long"]["llm_codex_run2"] - by_case["bridge_heldout_long"]["reference_beso"])
        / by_case["bridge_heldout_long"]["reference_beso"]
        * 100.0
    )
    ax2.annotate(
        "codex_run2: 1st on both\nbridges (-1.6% / -4.6%)",
        xy=(-0.22, c2_long),
        xytext=(0.45, -8.8),
        fontsize=7.6,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0),
        zorder=7,
    )
    ax2.annotate(
        "codex_run1 (+7.0%) &\nrandom_run1 (+19.9%) regress",
        xy=(2.0, 19.94),
        xytext=(0.82, 12.2),
        fontsize=7.6,
        color=SLATE_700,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=SLATE_300, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=SLATE_500, lw=0.9),
        zorder=7,
    )

    ax2.text(1.52, -10.9, "↓ Better than reference_beso", fontsize=7.6, color=TEAL, fontweight="bold")
    ax2.text(-0.44, 24.8, "↑ Regression vs. start baseline", fontsize=7.6, color=ROSE, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in case_specs], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(-0.48, 2.52)
    ax2.set_ylim(-11.8, 26.8)
    ax2.set_ylabel("Held-out P1 compliance Δ vs. reference_beso (%, ↓ better)", fontsize=8.8)
    ax2.set_title("B. Blind Held-Out Transfer (Individual Runs & Family Means ◇)", fontsize=10.2, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color=SLATE_300)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Clean legends outside the plots (zero overlap with data points!)
    h1, l1 = ax1.get_legend_handles_labels()
    fig.legend(
        h1,
        l1,
        loc="upper center",
        bbox_to_anchor=(0.255, 0.885),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_300,
    )
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h2,
        l2,
        loc="upper center",
        bbox_to_anchor=(0.745, 0.885),
        ncol=2,
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        edgecolor=SLATE_300,
    )

    fig.suptitle(
        "Phase 9 Outer-Loop Controls — Peak Potential, Mean Generalization & Cost Trade-Offs",
        fontsize=12.6,
        fontweight="bold",
        color=SLATE_900,
        y=0.972,
    )
    fig.text(
        0.5,
        0.918,
        f"Matched 144 dev FEM calls from reference_beso · Held-out 24-call 0.5 mm audit (max skfem P1 err = {max_err:.2e})",
        ha="center",
        fontsize=8.6,
        color=SLATE_500,
    )

    out = OUT_DIR / "outer_loop_tradeoff.png"
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor="white", pad_inches=0.14)
    plt.close(fig)
    return out


def main() -> None:
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        make_architecture_figure(),
        make_phase8_baselines_figure(),
        make_ablation_figure(),
        make_outer_loop_figure(),
    ]
    for path in generated:
        print(f"Generated {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
