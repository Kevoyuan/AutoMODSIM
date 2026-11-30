# Native 3D differentiable physics guidance

The new optional experiment uses full three-dimensional P1 tetrahedral elasticity on the fixed 10×5×4 cell domain, with SIMP stiffness, fixed end pads and two independently solved y/z load vectors. The soft objective is the mean of log(C_i/C_solid,i) plus a squared material-fraction penalty. A stiffness assembly and two-RHS solve is counted as one soft FEM call. The original binary eliminated-void FEM remains the final evaluator.

Inside the official Point-E Heun upsampler, the last two denoiser calls (by default) compute a smooth Gaussian point-support density on XYZ cell centers. The resulting 3D physical loss is differentiated with respect to the predicted clean upsample XYZ channels only; the fixed 1,024-point base, RGB channels and model weights are not optimized. The correction is RMS normalized and clipped to the upstream scaled coordinate interval. The official integration step uses the corrected prediction. The point-support field is a surrogate concentrated near generated points, not a calibrated solid occupancy field or a gradient through the pretrained SDF. No exact posterior sampling or guaranteed descent is claimed.

The final 4,096 points are evaluated using the pretrained neural SDF, full 3D connected projection and independent multi-load binary FEM. The unguided implementation must reproduce the official point sampler at the same seed. The two methods have equal denoiser counts but unequal soft FEM costs. Both use the same material budget. Record actual gradients, corrections, raw points, SDF, final physical fields and counts. No checkpoint redistribution, model training or 2D extrusion.

```sh
automodsim-native-guidance --upstream /tmp/point-e --out runs/native-guidance --steps 8 --guide-calls 2 --physicsnemo-check
```

The numerical tests verify both solid load compliances against the original FEM, finite differences and point-coordinate gradients. The dedicated workflow requires actual checkpoint inference, exact unguided parity within tolerance, nonzero corrections and independent final FEM. The experimental Point-E backend is a generic text-conditioned shape generator, not engineering-conditioned topology diffusion. This is a stacked change on PR #12; runtime verification and merge depend on that backend.
