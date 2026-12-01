# Hypothesis

At 3D step 3, scoring a one-cell bypass across perpendicular as well as
opposing occupied faces will lower compliance on at least one development
seed relative to exp_011. I predict all 20 proposals will remain feasible and
the normalized mean best compliance will improve by more than 1e-9 from
1.3100162446321573.

At 75% volume in exp_011, the opposing-face bypass reduced compliance from
0.014279457665465903 to 0.014200579962965856 on seed 11 and from
0.014534417565951497 to 0.014425757690137566 on seed 29. The final best
values were 0.014152596930492152 and 0.014219871846576995, respectively.
Exp_012's final-step donor penalty produced identical compliance traces,
so this experiment changes which vacancy receives material at step 3.

For each frontier vacancy, score every unordered pair of occupied faces
with positive energy. Multiply the weaker contact energy by the fraction
of the shortest occupied path that a two-edge route through the vacancy
would save, then sum across pairs. A perpendicular pair with an existing
two-edge route contributes zero. This tests whether longer detours around
missing corners identify useful reinforcement. Break ties by contact energy
and cell coordinates. Keep the existing donor order, contact protection,
connectivity check and one-cell exchange limit.

Use both 2D traces and 3D steps 0–2 as controls. Compare step-3 compliance
at matched occupied fraction, final best compliance on both seeds and the
normalized mean under the existing controller budget. Step 4 can receive
a different incumbent. Check feasibility and occupied fraction throughout.
