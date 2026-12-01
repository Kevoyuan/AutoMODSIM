# Round 5 Hypothesis: Full-Length Flange I-Beam (Root-Reinforced, Zero Tip Necking) + Anti-Protrusion Backtracking BESO

## Diagnosis of Round 4 (`exp_004`, score `1.6301` vs `exp_003` `1.6068`)
1. **Anti-Protrusion BESO Validated on Both Unchanged Priors**:
   - `cantilever_2d` improved to a new record **`0.15806`** (vs `0.15876` in `exp_003`), descending monotonically across all 4 steps (`0.2181 -> 0.1776 -> 0.1665 -> 0.1588 -> 0.15806`).
   - `multi_load_dev` broke through the Round 3 plateau (`0.011421`) to a new record **`0.011385`**, proving that domain-normalized void growth + face-contact weighting eliminates useless 1-face protrusions.
2. **Root Cause of `cantilever_3d` Regression (`0.0764` at Step 0)**:
   - The aggressive `(1 - 0.80*x)^2` taper cut away both top and bottom outer flanges at `x=8`, creating a severe necking bottleneck just before the loaded pad (`x=9`). Even so, Anti-Protrusion BESO recovered it by 78% (`0.0764 -> 0.01698`) in just 4 steps.

## Mechanical & Algorithmic Hypothesis
1. **Combine Round 4's Validated Anti-Protrusion Backtracking BESO with a Root-Reinforced, Full-Length Flange 3D Uniaxial I-Beam Prior**:
   - Restore full-length outer `y`-flanges (`|d_y| = 1`) all the way from `x=0` to `x=nx-1` (zero tip chamfering, eliminating any necking near the loaded pad).
   - Add mild root/end reinforcement (`end_tie`) so high-bending-moment root sections (`x=1`) stay thicker while mid-span I-beam side recesses (`|d_y| < 1, |d_z|` large) carry the 25% volume reduction without sacrificing $I_y$ or shear continuity.
2. **Slightly Tighter Initial Swap Fraction (`4.5%`)**:
   - Starting at `swap_frac = 0.045` (down from `0.050`) reduces Step-1 overshoot on near-optimal 3D priors (`cantilever_3d` and `multi_load_dev`), freeing more productive refinement steps within the 4-step BESO budget.

## Expected Outcome
- Simultaneously beat `exp_003` on all 3 cases (`cantilever_2d <= 0.1581`, `cantilever_3d < 0.0159`, `multi_load_dev <= 0.01138`), achieving a new best overall score below `1.59` with 100% feasibility.
