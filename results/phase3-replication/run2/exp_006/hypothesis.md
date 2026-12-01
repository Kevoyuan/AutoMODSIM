# Two-cell axial reinforcement in late 3D refinement

In accepted exp_003, both 3D seeds reached 0.014113187551585582 N·mm
at step 3. Step 4 increased compliance to 0.014588843077467684 and
0.014596255538522108 N·mm for seeds 11 and 29 respectively, despite both
proposals being feasible at 75% volume. Exp_004's smaller paired exchanges
reduced both final compliances to 0.014153098495705809 N·mm but improved
neither incumbent. A possible limitation is that adding cells individually
can overlook two adjacent void cells that together extend a spanwise rib.

At step 4 and later in 3D, consider adjacent void pairs along the span with
at least one cell touching the incumbent. Rank each pair on the geometry
with both cells present, using the existing energy-informed priority and
face-pair bonus plus a reward for occupied axial endpoints weighted by
their measured energy. Keep those endpoints and the mandatory pads while
removing the lowest-priority connected donors under the volume cap. Test
one feasible pair per proposal. Initialization, the first three refinement
steps, and the 2D proposal logic follow exp_003.

Test both development cases with seeds 11 and 29 at the original proposal
limits. Predict all 20 proposals remain feasible and at least one final
3D proposal improves on its entering incumbent of 0.014113187551585582
N·mm. The primary criterion is a normalized mean best compliance
improvement greater than 1e-9 from exp_003's 1.2738852424783464, with a
feasible result in every run. Compare final 3D proposals against the
matching exp_003 and exp_004 proposals to measure the effect of coordinated
additions. Compliance measurements come from the controller.
