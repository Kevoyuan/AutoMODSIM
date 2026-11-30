"""Frozen OAT DDIM with differentiable soft-density FEM latent guidance.

The gradient is taken at the predicted clean latent, not through the denoiser.
A bounded correction is applied to the next DDIM state. This is a heuristic
physics-guided sampler, not exact posterior sampling or model training.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .engine import save
from .fem import operators, traction
from .problems import mesh
from .pretrained_oat import (
    CASE_2D, align_density, condition_spec, load_models, sample_oat, score_density,
)
from .neural_research import AE_REVISION, LDM_REVISION


class SoftElasticity:
    """Differentiable 2D plane stress using the original triangular elements.

    Fixed full-domain mesh, SIMP interpolation and a positive stiffness floor.
    The final independent solver instead eliminates voids on a binary 3D mesh.
    """

    def __init__(self, problem=CASE_2D, *, floor=1e-3, power=3, volume_weight=30.0):
        import torch
        if not 0 < floor < 1 or power < 1 or volume_weight < 0:
            raise ValueError("invalid soft elasticity constants")
        self.problem, self.floor, self.power = problem, floor, power
        self.volume_weight = volume_weight
        points, cells, owners = mesh(problem.domain(), problem.spacing)
        B, D, vol = operators(points, cells, problem.young, problem.poisson)
        ke = (B.transpose(0, 2, 1) @ D @ B) * vol[:, None, None]
        dofs = (cells[:, :, None] * 2 + np.arange(2)).reshape(len(cells), -1)
        free = np.repeat(points[:, 0] != 0, 2)
        n = int(free.sum())
        mapping = np.full(points.size, -1, dtype=int)
        mapping[free] = np.arange(n)
        local = mapping[dofs]
        rr = np.repeat(local, dofs.shape[1], axis=1)
        cc = np.tile(local, (1, dofs.shape[1]))
        valid = (rr >= 0) & (cc >= 0)
        self.n = n
        self.indices = torch.as_tensor((rr*n+cc)[valid], dtype=torch.long)
        self.owners = torch.as_tensor(np.broadcast_to(owners[:,None], valid.shape)[valid].copy(), dtype=torch.long)
        self.values = torch.as_tensor(ke.reshape(valid.shape)[valid], dtype=torch.float64)
        self.force = torch.as_tensor(traction(points, cells, -problem.force, 1)[free], dtype=torch.float64)
        self.pads = torch.as_tensor(problem.pads())
        with torch.no_grad():
            self.reference = float(self.compliance(torch.ones(problem.shape, dtype=torch.float64)))
        if not np.isfinite(self.reference) or self.reference <= 0:
            raise ArithmeticError("invalid reference compliance")

    def compliance(self, rho):
        import torch
        if tuple(rho.shape) != self.problem.shape:
            raise ValueError("wrong density shape")
        rho = rho.to(dtype=torch.float64)
        rho = torch.where(self.pads, torch.ones_like(rho), rho)
        factors = self.floor + (1-self.floor)*rho.reshape(-1).pow(self.power)
        flat = torch.zeros(self.n*self.n, dtype=torch.float64)
        K = flat.index_add(0, self.indices, self.values*factors[self.owners]).reshape(self.n,self.n)
        displacement = torch.linalg.solve(K, self.force)
        return torch.dot(self.force, displacement)

    def loss(self, rho, *, volume_weight=None):
        import torch
        effective = torch.where(self.pads, torch.ones_like(rho), rho)
        compliance = self.compliance(effective)
        fraction = effective.mean()
        # Penalize both excess and insufficient material relative to the target.
        weight = self.volume_weight if volume_weight is None else volume_weight
        loss = torch.log(compliance/self.reference) + weight*(fraction-self.problem.fraction)**2
        return loss, compliance, fraction


def decode_latent(pipeline, z, grid):
    model, ae = pipeline.diffusion_model, pipeline.nfae
    z = z*model.latent_scale-model.latent_shift
    if ae.use_vq:
        raise ValueError("guidance requires a differentiable non-VQ decoder")
    field = ae.decoder(z)
    prediction = ae.renderer(field, grid["gt_coord"], grid["gt_cell"])[0]
    return prediction[0,0]


def soft_density(raw, problem, scale):
    import torch
    nx, ny = problem.shape
    if tuple(raw.shape) != (ny*scale,nx*scale):
        raise ValueError("unexpected differentiable decoder output")
    aligned = raw.reshape(ny,scale,nx,scale).mean(dim=(1,3)).T
    # Smooth bounded surrogate, not a binary or calibrated probability field.
    return torch.sigmoid(4*(aligned-0.5))


def sampling(pipeline, spec, seed, steps, strength, physics, *, scale=4,
             policy=None, trace_sink=None):
    import torch
    from OAT.DataUtils._utils import BatchDict, get_full_grid_cell
    coord, cell = get_full_grid_cell((spec["height"],spec["width"]))
    grid = BatchDict(gt_coord=[coord.unsqueeze(0)],gt_cell=[cell.unsqueeze(0)])
    bc = torch.tensor(spec["support"],dtype=torch.float32)
    load = torch.tensor(spec["loads"],dtype=torch.float32)
    cond = BatchDict(Cs=[torch.tensor([spec["aspect"]],dtype=torch.float32),
                         torch.tensor([[spec["volume_fraction"]]],dtype=torch.float32)],
                     BCs=[bc,load], BC_Batch=[torch.zeros(len(bc),dtype=torch.long),
                                              torch.zeros(len(load),dtype=torch.long)])
    cond["unconditioned"] = False
    model = pipeline.diffusion_model
    torch.manual_seed(seed)
    z = torch.randn((1,model.conv_in.in_channels,model.sample_size,model.sample_size),device="cpu")
    scheduler = pipeline.DDIM.InferenceScheduler
    scheduler.set_timesteps(steps)
    trace = []
    previous_fraction = physics.problem.fraction
    previous_ratio = 1.0
    for i,t in enumerate(scheduler.timesteps):
        row = dict(step=i,timestep=int(t),denoising_calls=0,soft_fem_calls=0,completed=False)
        try:
            with torch.no_grad():
                row["denoising_calls"] = 1
                prediction = model(z,t,**cond).sample
                result = scheduler.step(prediction,t,z)
                nxt = result.prev_sample
            if strength > 0 or policy is not None:
                progress = (i+1)/steps
                target = physics.problem.fraction
                penalty = physics.volume_weight
                if policy is not None:
                    penalty, raw_penalty = policy.penalty(progress, previous_fraction,
                                                         target, previous_ratio)
                    row["raw_volume_weight"] = raw_penalty
                clean = result.pred_original_sample.detach().requires_grad_(True)
                with torch.enable_grad():
                    raw = decode_latent(pipeline,clean,grid)
                    rho = soft_density(raw,physics.problem,scale)
                    row["soft_fem_calls"] = 1
                    loss,compliance,fraction = physics.loss(rho, volume_weight=penalty)
                    grad, = torch.autograd.grad(loss,clean)
                rms = grad.square().mean().sqrt()
                if not torch.isfinite(grad).all() or not torch.isfinite(loss):
                    raise ArithmeticError("nonfinite latent guidance")
                if float(rms) <= 1e-12:
                    raise ArithmeticError("zero latent guidance gradient")
                ratio = float(compliance.detach())/physics.reference
                current_fraction = float(fraction.detach())
                weight = strength*progress
                if policy is not None:
                    weight, raw_weight = policy.strength(progress,current_fraction,target,
                                                         ratio,float(rms))
                    row["raw_guidance_strength"] = raw_weight
                delta = -weight*grad.detach()/rms
                nxt = nxt + delta
                row.update(loss=float(loss.detach()),soft_compliance=float(compliance.detach()),
                           soft_fraction=current_fraction,compliance_ratio=ratio,
                           gradient_rms=float(rms),correction_rms=float(delta.square().mean().sqrt()),
                           guidance_strength=weight,volume_weight=penalty)
                previous_fraction, previous_ratio = current_fraction, ratio
            z = nxt.detach()
            row["completed"] = True
        finally:
            trace.append(row)
            if trace_sink is not None:
                trace_sink(trace)
    with torch.no_grad():
        raw = decode_latent(pipeline,z,grid).detach().float().numpy()
    if not np.isfinite(raw).all():
        raise ArithmeticError("nonfinite generated field")
    return raw,trace


def run(out,upstream,*,seeds=(11,29),steps=5,strength=0.05,threads=2,scale=4):
    import torch
    if (steps<1 or steps>1000 or threads<1 or not 0<strength<=1
            or not seeds or len(set(seeds))!=len(seeds) or min(seeds)<0 or scale<1):
        raise ValueError("invalid guidance settings")
    torch.set_num_threads(threads)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    pipeline,provenance=load_models(upstream,AE_REVISION,LDM_REVISION)
    spec=condition_spec(CASE_2D,scale)
    physics=SoftElasticity()
    save(out/"config.json",dict(provenance=provenance,seeds=seeds,steps=steps,
         strength=strength,scale=scale,conditions=spec,reference_compliance=physics.reference,
         floor=physics.floor,power=physics.power,volume_weight=physics.volume_weight,
         guidance="clean-latent gradient; RMS-normalized next-state correction"))
    rows=[]
    for seed in seeds:
        reference=sample_oat(pipeline,spec,seed,steps,1.0)
        for name,value in (("unguided",0.0),("guided",strength)):
            folder=out/f"{name}_{seed}"
            folder.mkdir()
            start=time.monotonic()
            raw,trace=sampling(pipeline,spec,seed,steps,value,physics,scale=scale)
            elapsed=time.monotonic()-start
            np.save(folder/"raw.npy",raw)
            save(folder/"sampling_trace.json",trace)
            parity=float(np.max(np.abs(raw-reference))) if value==0 else None
            if value==0:
                np.testing.assert_allclose(raw,reference,rtol=1e-5,atol=1e-6)
            metrics=score_density(folder/"physics",CASE_2D,align_density(raw,CASE_2D,scale))
            row=dict(seed=seed,method=name,sampling_seconds=elapsed,
                     soft_fem_calls=sum(r["soft_fem_calls"] for r in trace),
                     final_fem_calls=metrics["fem_calls"],upstream_max_abs_error=parity,
                     **metrics)
            rows.append(row)
            save(out/"results.json",rows)
    summary=dict(results=rows,mean_3d_compliance={
        name:float(np.mean([r["fem_3d"]["compliance"] for r in rows if r["method"]==name]))
        for name in ("unguided","guided")})
    save(out/"summary.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[11,29])
    parser.add_argument("--steps",type=int,default=5)
    parser.add_argument("--strength",type=float,default=0.05)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    result=run(args.out,args.upstream,seeds=tuple(args.seeds),steps=args.steps,
               strength=args.strength,threads=args.threads)
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
