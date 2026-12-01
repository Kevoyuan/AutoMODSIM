# A spanwise shear web for the 3D chord layout

Exp_001 went 20 for 20 on feasibility and improved the 2D incumbent
from 0.154148 at step 0 to 0.138861 and 0.137982 across the two seeds.
The 3D seeds started at 0.017235 and 0.017202 and finished at 0.016534
and 0.016491, above the exp_000 bests of 0.014279 and 0.015191.
The exchanges recovered some compliance in 3D, but the starting
geometry left both seeds with a gap to the earlier bests.

In 3D, the chord priority varies with span and bending height, so
cells across the width initially compete mostly on seeded jitter.
Giving a centered spanwise web its own priority should preserve
material that transfers shear between the outer chords. The web
priority broadens and shifts toward the loaded pad near the tip.
Use the same combined chord and web priority in both connected
pruning and the geometric term of energy-guided exchanges. Keep the
2D algorithm unchanged.

Under the existing five proposals per case and seeds 11 and 29,
predict 20 feasible proposals, lower step-0 3D compliance on both
seeds than exp_001, and lower best 3D compliance on both seeds.
The aggregate acceptance prediction is normalized mean best
compliance below 1.361133114325606. Compare the step-0 and best
compliance separately to test whether a better initial layout
survives the exchange sequence.
