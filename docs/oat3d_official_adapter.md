# Official OAT3D adapter

Official source: [HongRayChen/OAT3D](https://github.com/HongRayChen/OAT3D), pinned commit `4e422bad14e8ba278dbc4a771c07520bda682168`. The authors link [ggrayt/OAT3D_weights](https://huggingface.co/ggrayt/OAT3D_weights) and [the dataset](https://huggingface.co/datasets/ggrayt/oat3d). The official repository provides actual inference code, exact NPZ conditions, example problems and GPU installation instructions. The loader expects architecture.json, normalization.json and seven named safetensors files; the metadata audit checks them and records revision, byte sizes, checksums and any declared license. The code includes third-party notices, but that does not establish a license for all original code or checkpoints. Confirm upstream terms before use/redistribution. We do not vendor or redistribute weights/source.

## CPU preflight (no neural inference)

```sh
git clone https://github.com/HongRayChen/OAT3D.git /tmp/OAT3D
git -C /tmp/OAT3D checkout 4e422bad14e8ba278dbc4a771c07520bda682168
pip install -e .
automodsim-oat3d preflight --upstream /tmp/OAT3D --out runs/oat3d-preflight
automodsim-oat3d weights-metadata --out runs/weights-manifest.json
```

The packet uses native XYZ integer nodes and exactly the official arrays dims, vf, bcs, bc_c, loads, load_v and load_indptr. For a multi-load AutoMODSIM problem we export each independent RHS separately, rather than asserting the OAT3D load-object grouping optimizes independent load cases. The preflight directly loads the official standalone bng_field.py and calls its NumPy backend with the official normalization and options. A ZYX-to-XYZ transpose matches the upstream conditioning path. The resulting condition fields are not generated density, not independent FEM and not neural inference. The CI checks that changing from Y to Z load changes the actual official CPU field. Uniform force scaling is normalized out by upstream. The Hub metadata step may fail independently of CPU preflight if remote access is unavailable.

## Official inference (requires external GPU environment)

Follow the pinned upstream README to create a **separate** Linux/Python 3.10/CUDA/bfloat16 environment. It uses TorchSparse, FlashAttention and CuPy, and incompatible dependency versions may conflict with AutoMODSIM's other optional models. The official entry point explicitly rejects CPU devices. No CPU diffusion port is implemented. Download weights at the exact revision in the metadata manifest, e.g.:

```sh
hf download ggrayt/OAT3D_weights --revision <verified-revision> --local-dir /tmp/oat3d-weights
automodsim-engineering-3d --backend oat3d --case cantilever_3d \
  --upstream /tmp/OAT3D --weights /tmp/oat3d-weights \
  --weight-manifest runs/weights-manifest.json --gpu-python /path/to/gpu-env/bin/python \
  --device cuda:0 --out runs/oat3d
```

The backend verifies required file sizes and checksums from the supplied Hub manifest, invokes the pinned official generate.py with --raw and preserves each native float16 output and the subprocess log. The official dense support repair still runs; --raw skips the final load-contact filling. For multiple independent RHS, the controller takes the arithmetic mean of separate native generated densities as material priority, not a learned multi-load objective. The shared connected projection and independent binary FEM use the actual physical material, spacing, loads and volume cap. OAT3D itself uses normalized loads and does not receive arbitrary material constants. The model's fixed ten Euler steps per dense/sparse stage and CFG values are unchanged. Existing Point-E-only --steps/--scale/--prompt options do not control OAT3D. Missing weights, GPU failure or invalid native output stop the experiment; no fallback. The adapter's capability flag describes the upstream model, not an assertion that we have completed inference.

No GPU is provided by the CPU workflow. Real pretrained OAT3D inference, GPU memory/time requirements, output sensitivity and final engineering performance remain unverified until an actual model run succeeds. The exact CPU preflight and public metadata inspection are the evidence deliverables of this change.
