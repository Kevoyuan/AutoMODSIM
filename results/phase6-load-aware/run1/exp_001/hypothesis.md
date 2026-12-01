# Round 1 Hypothesis: Load-Axis-Aware Structural Prior + Connectivity-Preserving BESO Swaps

## Diagnosis of Baseline (`exp_000`)
- Baseline `random` achieves normalized score `1.9131` with frequent disconnected solids (`feasible_rate = 0.6` on `cantilever_2d`, `0.8` on `cantilever_3d` and `multi_load_dev` seed 29), wasting 20-40% of the 5-step budget.
- On `multi_load_dev` (`load_axes = [1, 2]`), random proposals produce highly asymmetric compliance between y- and z-loads (e.g. `0.0101` vs `0.0252`), indicating poor biaxial bending inertia.
- The baseline ignores `best["energy"]` completely, failing to exploit first-order strain-energy sensitivities.

## Hypothesis
Replacing random sampling with a two-stage deterministic mechanics-guided algorithm will achieve 100% feasibility and substantially lower normalized compliance (target < 1.35):
1. **Step 0 (Load-Axis-Aware Structural Prior)**: Build a single face-connected solid of exact volume `target` using a bending-inertia + taper priority field tailored to `problem["load_axes"]` (top/bottom flanges + shear web for uniaxial `[1]`; hollow perimeter box/tube for biaxial `[1, 2]`), guaranteed connected via shortest-path pad bridging + priority-first region growing.
2. **Steps 1+ (BESO Strain-Energy Swapping with Trust-Region Decay)**: Using `best["energy"]`, compute a normalized-convolution sensitivity field for solid and void cells, and perform connectivity-preserving swaps of the lowest-energy non-pad solid cells with the highest-sensitivity boundary void cells. Decay the swap fraction across steps (`0.14 -> 0.08 -> 0.05 -> 0.03`) so any non-improving step automatically acts as a smaller trust-region step from `best`.
