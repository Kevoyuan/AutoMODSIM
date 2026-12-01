# Use failed third samples to test loaded corner reinforcement

In exp_008, the repaired third proposals for seed 29 used 75% volume and
scored 0.575080755 in 2D and 0.069382166 in 3D. Their preceding incumbents
scored 0.192503024 and 0.017240158, respectively. The fourth proposals
then improved both incumbents to 0.179446563 and 0.016473987. Those results
motivate using the third slot for a small incumbent refinement when its
sample would need repair.

At step 2, replace an invalid sample when usable incumbent energies support
a positive-margin exchange. Fill one void at an inside corner, ranked by
the strongest perpendicular pair of occupied faces using median-scaled,
compressed energies. At the volume cap, remove a non-pad boundary cell
outside the receiver's supports, charging for its own energy and the
energy of its occupied neighbors. Select the connected exchange with the
largest gain minus cost. This tests whether adding material across a loaded
corner can improve the incumbent with a one-cell change. Subsequent
proposals use whichever incumbent the controller retains.

With the same five proposals per run on both cases and seeds 11 and 29,
predict 20 feasible proposals, at least one seed-29 step-2 proposal marked
`loaded_corner_fill` that beats its preceding incumbent, and a normalized
mean below exp_008's 1.5597641324075944 by more than 1e-9. Compare the third
proposals to their exp_008 counterparts and compare all four final bests
to detect any downstream regression. The controller measures compliance.
