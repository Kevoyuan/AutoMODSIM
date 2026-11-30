# Engineering-conditioned 3D generator interface

The existing solver supports rectangular, full-face clamped 3D cantilevers with one or two independent distributed end loads. The new interface represents exactly those supported conditions instead of promising arbitrary boundary conditions. It exports a versioned local interchange packet: XYZ voxel design and mandatory pad masks, full-domain tetrahedral mesh, physical node coordinates, fixed displacement DOFs, separate nodal force arrays, material constants, target volume and seed. The condition hash identifies the exact request. This is **AutoMODSIM's local format**, not an official OAT3D encoder. The FEM still owns the constraints, projection and final evaluation.

```sh
automodsim-engineering-3d --backend export --out runs/engineering-request
automodsim-engineering-3d --backend point-e --allow-generic --upstream /tmp/point-e --out runs/engineering-point-e
```

The Point-E adapter uses the existing real pretrained pipeline. Its provenance explicitly says the physical loads, constraints, material and target fraction are not passed into the neural model; only the seed and shape-dependent SDF rasterization are used alongside the text prompt. The controller applies geometry constraints and solves each load independently. A generic model cannot pass the engineering-conditioning gate unless the caller explicitly opts into generic generation. Neither a request hash nor a successful FEM establishes conditioning by itself.

The OAT3D paper ([arXiv:2611.29253](https://arxiv.org/abs/2611.29253), submitted November 22, 2026) describes sparse volumetric diffusion conditioned on engineering problems. The official OAT repository and OpenTO collection currently provide the earlier 2D model family; a compatible official 3D checkpoint/inference API has not been verified in this investigation. The OAT3D backend therefore fails explicitly without inference or fallback. Once the official checkpoint and license are confirmed, implement its precise condition mapping, test genuine paired input sensitivity (same seed with varied loads or supports), retain native outputs and provenance, and only then label it engineering-conditioned. CPU availability must be measured, not assumed.

Core tests check exact forces, constraints, packet export, finite native density, mismatch rejection and actual multi-load FEM on a labeled non-neural fixture. The optional live workflow uses the official Point-E weights on CPU and exercises the unified adapter. That validates the interchange and existing generic backend, not OAT3D or structural model conditioning. No retraining or weights redistribution.

## Official implementation discovered

The authors' [OAT3D inference repository](https://github.com/HongRayChen/OAT3D) now provides an explicit native NPZ condition schema and GPU inference entry point. The [official adapter and CPU preflight](oat3d_official_adapter.md) supersede the earlier unavailable-backend placeholder. The new path requires verified weight files and an external CUDA/bfloat16 environment; actual neural inference remains unverified. The generic Point-E path remains separate.
