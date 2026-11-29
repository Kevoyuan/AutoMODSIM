# Optional PhysicsNeMo geometry backend

The adapter targets nvidia-physicsnemo 2.3.0. It passes the actual simplex arrays to Mesh(points=..., cells=...) on CPU and sums mesh.cell_areas. For tetrahedra this property represents geometric volume. The check command compares a solid 3D cantilever against its voxel volume of 200 mm³. The standalone adapter accepts the saved geometry of an optimized design. [Tagged Mesh implementation](https://github.com/NVIDIA/physicsnemo/blob/v2.3.0/physicsnemo/mesh/mesh.py)

In a separate compatible environment, install the project with its physicsnemo extra, run automodsim check-integrations and then python integrations/physicsnemo/measure.py with a best.npz path. The reference host resolved the package but failed building NVTX. The optional test is skipped, so these calls are source-checked and runtime-unverified. The default numerical path constructs and measures its own simplices. [Installation evidence](technical_feasibility.md)

NVIDIA documents mesh geometry, SDF queries and a CUDA signed-distance example. The older physicsnemo-sym CSG primitives are a different API. PhysicsInformer computes PDE residuals given equations and field data. The CPU experiment does not require a differentiable surrogate, and its binary material selection breaks a continuous gradient path to diffusion latents. Surface sampling, differentiable mesh refinement and PhysicsInformer are potential integrations. [Physics-guided methods](https://docs.nvidia.com/physicsnemo/26.11/user-guide/physics_addition.html)

## Native 3D implicit geometry study

`automodsim-implicit` is an optional separate study that constructs a rectangular 3D cantilever with a through-elliptical hole (not a 2D neural model). The negative-inside implicit field is passed to the documented PhysicsNeMo 26.11 `mesh_implicit_domain` API on CPU. The resulting tetrahedra go to the same elasticity assembly used by voxel benchmarks; no voxel projection or fake mesher is used. The existing voxel autoresearch benchmark and its proposal interface remain independent.

```sh
# Use a clean Linux Python 3.12 virtual environment.
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[physicsnemo]'
automodsim-implicit --out runs/implicit --hole 3.4 1.7 --hole 3.6 1.6 --h 0.35
```

All candidates are checked for connected, nondegenerate tetrahedra, design bounds and complete load/clamp faces. The analytic hole volume is also checked against the computed mesh volume, and both must satisfy the material cap for acceptance. The solver uses the actual mesh for stiffness and displacement. Element p95 stress remains an unweighted diagnostic, not a failure limit. Mesh discrepancy is screened, not a proof of convergence; test finer h separately. The study saves actual points, tetrahedra, physical fields, costs, and candidate metrics in NPZ/JSON.

The geometry adapter is based on [PhysicsNeMo 26.11 implicit meshing documentation](https://docs.nvidia.com/physicsnemo/26.11/physicsnemo/api/mesh/generate.html). The optional Linux workflow attempts installation and a real end-to-end simulation. Until that workflow or an equivalent local run succeeds, mark the new backend runtime-unverified. It does not claim pretrained diffusion, physics-gradient-guided sampling, or integration into the autonomous outer research loop. The original source hashes change when the shared FEM module is refactored; reproduce historical research at its original revision.

The first Linux integration run successfully installed PhysicsNeMo 2.3.0 and imported the implicit mesher. At h=0.8 mm the candidate failed the existing 8% domain-volume discrepancy guard. The default and smoke test now use h=0.35 mm to resolve the narrow ligaments more finely, retaining the original guard. Error messages report both measured and analytic volume. The finer result still requires a successful runtime test; mesh convergence is a separate milestone. [Initial failed run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46301310291)

## Verified CPU geometry run

The corrected PR #3 integration completed on Linux CPU with PhysicsNeMo 2.3.0 at h=0.35 mm. Candidate (3.4, 1.7) had 19,109 tetrahedra, measured volume 126.2644476 mm³ and compliance 0.04278113465 N mm. Candidate (3.6, 1.6) had 19,310 tetrahedra, measured volume 126.5564756 mm³ and compliance 0.04211097547 N mm. Both satisfied the volume cap and geometry checks. [Actual workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46304042650). This is not a mesh convergence or industrial validation study.

## Implicit autoresearch

The optional research command now supports the ellipse family with its own immutable numerical contract. Every proposal returns two radii; the controller owns the implicit field, mesher, constraints and FEM. Two rectangular development domains and fixed seeds are evaluated under equal proposal budgets. The outer loop compares normalized compliance, preserves source and physical fields, and retains only a revision with a feasible result in every case/seed and a strictly improved aggregate score. Invalid geometry uses a proposal but no mesh or FEM call; each charged meshing and solver attempt is recorded separately.

```sh
automodsim-implicit-research --out runs/implicit-research \
  --iterations 3 --budget 3 --total-proposals 36
```

The default heuristic compares three human-authored search policies. For a live authenticated Codex installation, add `--agent-env HOME --agent-env CODEX_HOME --agent-command automodsim-codex-editor` at the end of the command, and set a suitable wall-clock budget. The adapter receives the implicit contract, source, and historical per-candidate evidence. Authentication is not required for the default heuristic. This interface is intended for trusted local execution; the subprocess is not a security sandbox.

The mutable algorithm controls how ellipse parameters are proposed, not arbitrary SDF code or topology generation. Held-out validation, mesh convergence, native pretrained generation, and real model-driven algorithm discovery remain separate milestones. The optional GitHub workflow executes a small actual PhysicsNeMo research study; check its logs and artifacts for verification, rather than treating implementation as a successful run.

## Verified implicit autoresearch reference

PR #4 completed the actual PhysicsNeMo CPU research workflow: two rectangular domains, seed 11, two proposals per domain per revision. Random scored 2.852531141 (4 meshes, 2 FEM calls); adaptive scored 2.601993836 (4 meshes, 4 FEM calls) and was kept. This is a fixed-proposal smoke study, not equal-FEM-budget evidence or live LLM discovery. [Workflow and artifacts](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46305335484).

## Composable implicit geometry family

```sh
automodsim-implicit-research --family composite --out runs/composite-research \
  --iterations 3 --budget 3 --total-proposals 36
```

The declarative geometry contract permits one to four void primitives: through-z elliptical cylinders and enclosed ellipsoids. It subtracts their Boolean union from the fixed box using a maximum of negative-inside-material level sets. Bounding boxes must have a 0.5 mm separation along at least one coordinate for every pair, ensuring disjoint voids and a conservative ligament; outer walls and end pads have the same minimum thickness except the intentional through-z openings. Thus analytic material volume is exact for the validated shape. The independent mesh, connectivity, face-area, volume and FEM checks remain in force. The same outer controller supports single-hole, double-hole and adaptive double-hole search policies and external algorithm edits using the composite schema.

The dedicated Linux workflow runs a real double-hole mesh-to-FEM test and a small composite research comparison. Verify its results before claiming runtime support. Ellipsoids have analytic and contract tests but their enclosed-cavity meshing is not yet demonstrated by the smoke workflow. This is a deliberately bounded constructive-geometry language, not unrestricted CSG, arbitrary SDF code, neural generation, industrial validation or a manufacturability guarantee.
