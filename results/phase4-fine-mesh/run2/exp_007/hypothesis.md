# Refine the 3D incumbent using neighborhood strain energy

In exp_006, the fourth proposal lowered 3D compliance from 0.01595027
to 0.01582840 for seed 11 and from 0.01724016 to 0.01647399 for seed 29.
The fifth proposals scored 0.01756779 and 0.02764174 at the same 0.75
volume fraction. In 2D, the fifth proposal produced seed 11's run best
of 0.19250302, so keep the 2D proposal schedule intact.

On the fifth 3D proposal, compress the incumbent's positive strain-energy
scale using the median, then blend each solid cell's weight equally with
the mean weight of its occupied face neighbors. Rank voids with at least
two occupied faces by the sum of those smoothed support weights divided
by the number of domain faces available for neighbors. This rewards
support across several faces. Rank boundary donors by the larger of
their own and smoothed weights to retain low-energy cells embedded in
loaded neighborhoods. Trade up to 2% of the target cell count, rounded
with a minimum of one, for receivers whose heuristic score exceeds the
donor cost. Preserve pads and receiver supports and check connectivity
after each removal. Use the existing sampled proposal if no change is
possible. The scores are geometric heuristics for choosing exchanges.

With five proposals per run on both development cases and seeds 11 and
29, predict 20 feasible proposals and at least one fifth proposal marked
`interface_exchange` that beats its preceding 3D incumbent. Predict a
controller-normalized mean below exp_006's 1.5647504258398204 by more than
1e-9. Compare each fifth 3D proposal against both its preceding incumbent
and the corresponding exp_006 fifth proposal. Compare the 2D run bests
against 0.1925030241771265 and 0.17944656342997428 for seeds 11 and 29.
