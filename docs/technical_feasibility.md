# Feasibility record

| Component | Evidence and status |
| --- | --- |
| NumPy/SciPy geometry and elasticity | Executed on macOS arm64, CPython 3.12.13, NumPy 1.26.4 and SciPy 1.13.1. Archived actual binary masks, triangles/tetrahedra and solved fields. |
| PhysicsNeMo-Mesh 2.3.0 | Checked the tagged Mesh constructor and cell_areas implementation. Resolved dependencies in a separate Python 3.12 environment. Installation stopped while compiling nvtx 0.2.17 because the host requires Xcode license acceptance. The CPU smoke probe in the core environment reports the missing optional dependency. No PhysicsNeMo result is included in the scores. |
| Pretrained TopoDiff | The authors' public trained-model link resolves to a shared Dropbox folder. The upstream sampler loads diffusion, regressor and floating-material classifier state dictionaries, reads conditioning inputs and explicitly calls .cuda() on them. CPU checkpoint deserialization alone is insufficient for CPU inference. Weight licenses, downloaded tensor identities and compatibility with the NVIDIA implementation were not established. No checkpoint was loaded. |
| Diffusion guidance | The upstream 2D sampler differentiates learned guidance signals. AutoMODSIM performs physical candidate selection and post-generation refinement using actual FEM energies. It has no gradient through the binary geometry selection and FEM into diffusion sampling. |
| Coding agents | The local command contract is exercised with a scripted editor. Vendor CLIs, token consumption and billing were not tested. |

For the optional backend, try installing the physicsnemo extra in a separate supported environment. Then run the explicit volume probe against the CPU reference. Reproducing the original TopoDiff workflow requires its conditioning data, compatible code and three authorized checkpoint files. A future adapter should record checksums and model version, reproduce the original sampler output, align the physical boundary and load channels, and independently validate the projected field. Feeding an already registered density field through the local projection has a test. No native 3D pretrained generator is part of this release.

[Original TopoDiff sampler](https://github.com/francoismaze/topodiff/blob/main/scripts/topodiff_sample.py) · [Pretrained model project](https://decode.mit.edu/projects/topodiff/) · [NVIDIA recipe](https://docs.nvidia.com/physicsnemo/26.11/physicsnemo/examples/generative/topodiff/README.html)

## OAT pretrained integration

The new optional OAT adapter targets official Hub safetensors and a pinned upstream code revision. It uses the official conditional DDIM pipeline and explicit independent 2D/3D FEM projection. Refer to [the model integration guide](pretrained_generation.md) and dedicated workflow for actual inference evidence. TopoDiff's original CUDA and checkpoint-compatibility limitations remain unchanged. The earlier PhysicsNeMo installation failure was resolved for the Linux implicit meshing workflow; see [verified results](physicsnemo_integration.md).
