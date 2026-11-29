# Structural TopoDiff interchange

The supported local entry point is python integrations/topodiff/evaluate_field.py field.npy after installing AutoMODSIM. Supply an aligned 16 × 6 finite density field, with x indexed first and larger values denoting solid. Axis orientation, load registration and resampling from the native generator grid must be resolved by the exporting application. The bridge preserves pads, applies the volume budget and runs connectivity and plane-stress FEM checks. The density projection test uses a known procedural field.

The upstream conditional sampler consumes 2D inputs and CUDA tensors. Official sampling has not run on this host. The original checkpoint format and the NVIDIA reimplementation are unverified as a pair. A future extrusion would be a 2D generative topology with 3D reconstruction and validation. [Feasibility and sources](../../docs/technical_feasibility.md)
