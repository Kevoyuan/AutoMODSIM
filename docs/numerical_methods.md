# Numerical verification

Each occupied square is divided into two triangles; each cube into six tetrahedra by coordinate permutations. Neighboring cells share face triangulations. The solver assembles first-order simplex stiffnesses BᵀDB times area or volume. Inverting the affine basis matrix gives constant shape gradients. Engineering shear components use the order xy in 2D and xy, xz, yz in 3D. The 2D law is plane stress with unit out-of-plane thickness. Three-dimensional elements use the full isotropic Lamé law. All cases use E = 70,000 MPa, ν = 0.30 and density 2.7e-6 kg/mm³.

The loaded face integral distributes traction according to segment length or triangular face area. Every displacement component at x = 0 is eliminated. SciPy solves the reduced sparse system for all load columns. The solver checks free-DOF residuals and rejects rank warnings, invalid material and zero-volume elements. Empty cells have no elements. Reactions are Ku − F, compliance is Fᵀu and stored strain energy is the sum of ½ εᵀσ V over all elements. The diagnostic stress statistic is the largest per-load 95th percentile of element von Mises stress over all occupied elements. Elements in each regular grid have equal volume.

The manufactured affine field test recovers constant normal strains and zero shear on triangles and tetrahedra. An independent 3D axial test uses ν = 0 and a uniform axial traction and checks FL/(EA) and F²L/(EA). The suite checks clamp displacement, reaction equilibrium and energy consistency for every benchmark.

| Solid cantilever compliance in N mm | 1 mm cells | 0.5 mm cells | 1/3 mm cells |
| --- | ---: | ---: | ---: |
| 2D | 0.1088981 | 0.1164663 | 0.1180506 |
| 3D | 0.0114139 | 0.0127092 | 0.0130176 |

The refinement study fixes the exterior dimensions and total applied force. The increase in compliance is consistent with decreasing discretization stiffness. These measurements concern the solid reference. They do not establish convergence of voxelized optimized topologies. [Executable checks](../tests/test_framework.py)
