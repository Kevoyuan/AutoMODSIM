# Transverse shear flexibility in the 3D initial carve

In accepted exp_004, the 3D seeds started at compliance 0.01806277 and
0.01808786 and finished at 0.01602104 and 0.01600127. Both starting proposals
were weaker than the corresponding exp_002 starts (0.01723498 and 0.01720183).
Exp_005 raised both starting values above 0.0209 when it favored overlap
between spanwise sections. Exp_009 also worsened both starts when it favored
compact voids. All exp_004 proposals were feasible, so this iteration targets
the distribution of material within the initial 3D sections.

The accepted shear term assigns identical shear cost to every deletion in a
section of a given area. Replace half of that term with the marginal change in
a row-based shear flexibility proxy. The bending-axis first moment estimates
which row interfaces carry the most shear, and their shared row width
approximates the material available to carry it. This should preserve wider
ligaments where shear flow is high while still allowing the bending term to
protect the outer fibers. The proxy uses row counts and approximates the
interface width by the smaller row count.

Predict lower step-0 compliance on both 3D seeds than exp_004, 20 feasible
proposals, and normalized mean best compliance below 1.3392010094394216
under the same five proposal slots per case and seeds 11 and 29. Compare
step-0 3D compliance and final best compliance on all four case/seed pairs.
The controller will measure whether better starts carry through to better
final designs.
