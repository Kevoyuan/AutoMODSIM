# Architecture

```mermaid
flowchart TD
  CLI[CLI] --> E[Research controller]
  E --> A[Heuristic or external command]
  A --> W[Temporary strategy source]
  W --> S[JSON proposal worker]
  S --> V[Fixed feasibility tests]
  V --> M[Occupied simplex mesh]
  M --> K[Sparse elasticity solver]
  K --> R[Metric and field archive]
  R --> S
  R --> E
  E --> J[Accepted source, journal and all revisions]
  J --> P[Research report]
```

The trusted controller owns the case seeds, budget and solver. A worker only returns a candidate and optional JSON parameters. A new strategy can use any geometry operation it can express through that mask. The immutable Problem dataclass and mesh(mask, spacing) define the regular-grid backend. The evaluator returns a metrics dictionary and numeric field arrays. To introduce another solver or mesh family, create a separately identified trusted benchmark harness and rerun its verification tests. Source hashing intentionally locks backend choice within a study. The historical harness also accepts injected geometry and FEM functions.

The optional PhysicsNeMo adapter consumes the same points and cells as the CPU solver. The density adapter feeds 2D external generator output into the same physical validation path.
