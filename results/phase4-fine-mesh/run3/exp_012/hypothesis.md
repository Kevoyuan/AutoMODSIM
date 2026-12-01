# Hypothesis

At step 4, extending one axial fiber with two consecutive cells supported by
the surrounding solid will lower compliance below the incoming incumbent for
at least one of the two 3D development seeds. Under the existing proposal
limits, both cantilevers and seeds 11 and 29 must yield feasible best results,
and normalized mean best compliance must improve by more than 1e-9 from
exp_011's 1.4071363701307722.

In exp_011, all 20 proposals were feasible at 75% volume. The 3D step-3
single-gap bridges lowered compliance from 0.015975288 and 0.015974794 to
0.015847990 and 0.015856038 for seeds 11 and 29. The broad step-4 exchanges
then scored 0.019446355 and 0.020507406. The single-cell axial-contact and
shared-face stiffness trials in exp_007 and exp_009 reproduced both incoming
incumbent scores. A two-cell addition can create a spanwise face between two
new cells that is unavailable to a single-cell exchange.

Consider consecutive axial void pairs with at least one occupied axial end
and an incumbent face contact at each new cell. Rank pairs by the number and
incumbent strain energy of their axial ends plus the geometric prior. Fund
one pair from low-energy donors, penalizing lost axial faces and protecting
the new pair's existing contacts. Check face connectivity after each removal
and use the incumbent if no pair can be funded within the target. Compare
step-4 compliance with the incoming 3D best scores and use the returned
method to distinguish an exercised exchange from an incumbent fallback.
