# Measure a generated simplex mesh

Install the optional physicsnemo extra in a separate compatible environment. The check-integrations command runs a solid reference-volume probe. To use evaluated design data, run:

```sh
python integrations/physicsnemo/measure.py results/study/exp_002/cantilever_3d_11/best.npz
```

The CPU evaluator measured 150 mm³ for this design. The adapter targets PhysicsNeMo 2.3.0. Its local installation attempt stopped building NVTX, so a matching PhysicsNeMo measurement remains unverified. [API and limitations](../../docs/physicsnemo_integration.md)

## Implicit mesh to FEM

A separate native 3D implicit geometry study is now available via `automodsim-implicit`. It calls PhysicsNeMo's CPU volume mesher and passes the tetrahedra to the numerical solver. Installation, verification protocol, limitations and the actual commands are in [the integration guide](../../docs/physicsnemo_integration.md). Check the optional PhysicsNeMo CPU GitHub Actions workflow for runtime evidence.
