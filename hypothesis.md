# Development complete: independent validation protocol

Exact Experiment 05 source restored and frozen in research_freeze.json.
No new hypothesis or source revision may be selected using final results.
Use existing public held-out suite: bracket, independent-load, long beam,
wide independent-load, seeds 47 and 83; five proposals / five FEM attempts
as separate comparisons with proposal cap 25. Preserve incomplete scores
as null and report actual calls. No claim of hidden test data.

Secondary SIMP comparison: the existing SIMP implementation only supports
full rectangular 3D domains; exclude bracket from this comparison only.
Use three supported held-out domains, ten charged FEM calls per episode:
five soft plus five binary SIMP calls versus ten binary calls for the frozen
algorithm, max 50 proposals. SIMP is deterministic, run once per domain,
compare to frozen algorithm mean across two seeds, not independent SIMP
replicates. Both evaluated at the same mesh and volume allowance. No
refinement or tuning. Record per-domain and aggregate compliance, actual
calls and time. Equal solve counts do not guarantee equal compute cost.
Neither results nor workflow success authorize further development tuning.
