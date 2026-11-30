# Limits of the Research Preview

## Physical and numerical limitations

- Small-strain static isotropic linear elasticity only. No yielding, contact, buckling, fatigue, dynamics, multiphysics, or verified manufacturing and strength constraints. Stress P95 is a mesh-dependent diagnostic, not a failure criterion.
- Face connectivity and complete end pads screen gross geometric failures, but do not certify manufacturability, wall thickness, CAD watertightness, or absence of artificial point contacts. Supports are idealized full-face clamps, not detailed fasteners.
- Fixed-geometry re-evaluation of 23 archived selections (19 unique masks, 57 solves) found substantial compliance changes between 1, 0.5 and 1/3 mm. Mesh convergence is not established. These are frozen voxel geometries, not fine-grid reoptimization. See [fine-mesh audit](fine_mesh_comparison.md).
- Conventional filtered SIMP is implemented and verified on small rectangular domains; the comparison budgets are deliberately short. Equal charged stiffness solves do not imply equal computational cost. No comparison establishes industrial optimizer superiority.

## Generalization and model capabilities

- Development and hold-out cases remain small related beam-like domains. Some deterministic algorithms repeat across seeds; do not treat them as independent observations. The [frozen native hold-out](native_3d_heldout.md) and [cross-problem source transfer](cross_problem_validation.md) do not establish stable LLM superiority.
- OAT is an engineering-conditioned 2D model with 3D extrusion. Point-E is a generic native 3D shape prior, not an engineering-conditioned neural generator. The differentiable soft elasticity/point support used during guidance differs from the independent binary evaluation.
- The [official OAT3D adapter](oat3d_official_adapter.md) exports official conditions and has verified CPU BNG preflight. It has not run pretrained OAT3D inference, and CUDA, checkpoint licensing and runtime requirements remain open. No CPU diffusion port is offered.
- No model training, no bundled weights or claims of industrial design certification. The unified native profile uses a fixed rectangular dual-load problem.

## Execution and security

- The trusted-local external editor and proposal process boundary is not a security sandbox. Source fingerprints and deadlines detect or reduce accidental interference but cannot prevent malicious private solver calls or access to same-user resources.
- Bounded Qwen source and formula validators restrict syntax but do not constitute a formal security boundary. Arbitrary external code must be executed in an isolated environment with restricted networking, read-only inputs, no credentials and resource limits.
- POSIX process groups and timers are used. Windows is not a validated target; peak memory and disk use are not hard-capped. Optional upstream package support differs from the minimal CPU package.
- GitHub Actions evidence artifacts have retention limits. Model checkpoints are external, revision-pinned where supported; package dependencies and external services can change.
