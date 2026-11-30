# Native 3D neural generation bridge

## Model selection and limitations

OAT3D (https://arxiv.org/abs/2611.29253) is the relevant engineering-conditioned volumetric diffusion research; no usable published checkpoint and CPU path were verified in this investigation. NITO (https://github.com/ahnobari/NITO_Public) is a direct conditional neural field predictor; the checked download script and standard evaluation script list 2D checkpoints, not verified 3D generative weights. Do not equate either a prediction network or a 2D extrusion with native generative inference.

As an independently testable first bridge, use official Point-E (https://github.com/openai/point-e) at pinned commit fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f, with its text-conditioned 40M base diffusion, 3D point upsampler and SDF regression checkpoint. See the [official model card](https://github.com/openai/point-e/blob/main/model-card.md). This is a general object-shape prior, NOT a minimum-compliance, load-conditioned topology model. The upstream model card cautions against precision-critical and commercial uses. This experiment is research only; no model weights are redistributed, and use remains subject to upstream terms.

## Method and evidence

The actual neural generator outputs 4,096 XYZ points. The pretrained SDF regressor queries all three axes directly, giving a native 20 x 10 x 8 field at default scale 2. A fixed per-axis affine mapping from the normalized model cube to the physical rectangular domain and cell averaging produce the 10 x 5 x 4 field. Negative SDF is used as material priority; raw output and its zero-crossing status are archived. The mapping distorts aspect ratio and is not a physical or CAD reconstruction of the prompt.

The independent deterministic six-neighbor connected projection preserves both full end pads and an exact 65% discrete volume budget by a weighted shortest path and frontier growth. The projected solid may differ substantially from the raw shape. Both the neural and seeded random field use the same projection, the same tetrahedral FEM and independent y and z load cases. The optional PhysicsNeMo check measures that exact tetrahedral mesh volume; it is not PhysicsNeMo implicit remeshing. This is native three-dimensional point diffusion + neural SDF + 3D physics evaluation, not native structural topology diffusion or in-loop physics guidance. Axis variation is recorded for the raw field, aligned field and projected mask; no assertion that all model shapes remain non-extruded after projection.

The upstream PyTorch checkpoint files are loaded with weights_only=True and strict state-dict matching; URL, SHA-256, size and source revision are recorded. The upstream CLIP dependency and its own checkpoint loading are not controlled by the three checkpoint hashes. No random-weight fallback. The workflow does not upload checkpoint files. A short 8-step-per-stage CPU run is exploratory and not equivalent to the original full sampling protocol.

```sh
git clone https://github.com/openai/point-e.git /tmp/point-e
git -C /tmp/point-e checkout fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[physicsnemo]' /tmp/point-e
python -m pip install --no-deps --force-reinstall 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
automodsim-native-3d --upstream /tmp/point-e --out runs/native-3d --steps 8 --physicsnemo-check
```

Unit tests use non-neural numerical fixtures only. The dedicated workflow requires actual checkpoint inference, 4,096 generated points, nonconstant three-axis SDF, real two-load FEM and PhysicsNeMo volume validation. Actual download, CPU runtime and neural geometry quality are unverified until the workflow completes. The one-seed random comparison is not statistical or industrial validation. The next step is to substitute an engineering-conditioned 3D generator when its source, weights and runtime can be verified.

## Verified native Point-E run

The repaired clean-checkout workflow completed the actual pretrained inference and independent volume validation. It generated 4,096 points in 178.72 seconds (excluding checkpoint loading), and queried the native 20×10×8 SDF in 2.84 seconds. The generated field and projected mask both varied along all three axes. At the same 130 mm³ material volume, projected neural mean compliance was 0.0372884613 N mm and random was 0.0434277351 N mm, a 14.14% reduction in this single exploratory sample. The Y and Z loads were solved independently; the neural Y-load result was slightly worse and Z-load result better. This is not a statistical, engineering-conditioning or industrial-quality claim. [Original successful workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46381056598).

For new post-rc1 runs, the [reviewed checkpoint manifest](patch_cr004.md) pins the three Point-E weights and the official CLIP dependency. Use the rc1 release tag for original archived evidence.
