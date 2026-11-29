# Measure a generated simplex mesh

Install the optional physicsnemo extra in a separate compatible environment. The check-integrations command runs a solid reference-volume probe. To use evaluated design data, run:

```sh
python integrations/physicsnemo/measure.py results/study/exp_002/cantilever_3d_11/best.npz
```

The CPU evaluator measured 150 mm³ for this design. The adapter targets PhysicsNeMo 2.3.0. Its local installation attempt stopped building NVTX, so a matching PhysicsNeMo measurement remains unverified. [API and limitations](../../docs/physicsnemo_integration.md)
