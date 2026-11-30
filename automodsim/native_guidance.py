"""3D elastic gradients inside Point-E upsampling; no learned-weight changes.

A smooth point-support field, not the neural SDF, is used for the inner loss.
The final neural SDF, projection, and eliminated-void tetrahedral FEM remain
independent. Guidance corrects predicted clean XYZ channels, not RGB.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np

from .engine import save
from .fem import operators, traction
from .problems import mesh
from .native_3d import (PROBLEM, PROMPT, MODEL_NAMES, align_field, axial_variation,
                        grid_coordinates, load_models, generate_points, query_sdf, score)


class SoftElasticity3D:
    """Full-domain SIMP elasticity with two independent distributed loads."""
    def __init__(self, problem=PROBLEM, *, floor=1e-3, power=3, volume_weight=30.0):
        import torch
        if len(problem.shape)!=3 or problem.name!="multi_load" or not problem.domain().all():
            raise ValueError("expected rectangular 3D multi-load domain")
        if not (0<floor<1 and power>=1 and volume_weight>=0):
            raise ValueError("invalid physical settings")
        self.problem,self.floor,self.power,self.volume_weight=problem,floor,power,volume_weight
        points,cells,owners=mesh(problem.domain(),problem.spacing)
        B,D,vol=operators(points,cells,problem.young,problem.poisson)
        ke=(B.transpose(0,2,1)@D@B)*vol[:,None,None]
        dofs=(cells[:,:,None]*3+np.arange(3)).reshape(len(cells),-1)
        free=np.repeat(points[:,0]!=0,3)
        self.n=int(free.sum())
        mapping=np.full(points.size,-1,dtype=int)
        mapping[free]=np.arange(self.n)
        local=mapping[dofs]
        rr=np.repeat(local,dofs.shape[1],axis=1)
        cc=np.tile(local,(1,dofs.shape[1]))
        valid=(rr>=0)&(cc>=0)
        self.indices=torch.as_tensor((rr*self.n+cc)[valid],dtype=torch.long)
        self.owners=torch.as_tensor(np.broadcast_to(owners[:,None],valid.shape)[valid].copy(),dtype=torch.long)
        self.values=torch.as_tensor(ke.reshape(valid.shape)[valid],dtype=torch.float64)
        self.force=torch.as_tensor(np.column_stack([
            traction(points,cells,-problem.force,axis)[free] for axis in (1,2)]),dtype=torch.float64)
        self.pads=torch.as_tensor(problem.pads())
        with torch.no_grad():
            self.reference=self.compliances(torch.ones(problem.shape,dtype=torch.float64)).detach()
        if not torch.isfinite(self.reference).all() or not (self.reference>0).all():
            raise ArithmeticError("invalid solid reference")

    def compliances(self,rho):
        import torch
        if tuple(rho.shape)!=self.problem.shape or not torch.isfinite(rho).all():
            raise ValueError("invalid soft density")
        rho=torch.where(self.pads,torch.ones_like(rho),rho).to(torch.float64)
        if bool(((rho<0)|(rho>1)).any()):
            raise ValueError("density outside [0,1]")
        factors=self.floor+(1-self.floor)*rho.reshape(-1).pow(self.power)
        K=torch.zeros(self.n*self.n,dtype=torch.float64).index_add(
            0,self.indices,self.values*factors[self.owners]).reshape(self.n,self.n)
        displacement=torch.linalg.solve(K,self.force)
        return (displacement*self.force).sum(dim=0)

    def loss(self,rho):
        import torch
        effective=torch.where(self.pads,torch.ones_like(rho),rho)
        values=self.compliances(effective)
        fraction=effective.mean()
        loss=torch.log(values/self.reference).mean()+self.volume_weight*(fraction-self.problem.fraction)**2
        return loss,values,fraction


def point_support(xyz,shape,*,bandwidth=0.09,gain=40.0):
    """Smooth support near generated points; not calibrated solid occupancy."""
    import torch
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not xyz.shape[0] or bandwidth<=0 or gain<=0:
        raise ValueError("invalid point-support input")
    grid=torch.as_tensor(grid_coordinates(shape,1).reshape(-1,3),
                         dtype=xyz.dtype,device=xyz.device)
    squared=(grid[:,None,:]-xyz[None,:,:]).square().sum(dim=-1)
    support=torch.exp(-squared/(2*bandwidth**2)).mean(dim=1)
    return (-torch.expm1(-gain*support)).reshape(shape)


def correct_prediction(prediction,base_xyz,physics,strength):
    """Differentiate the physical loss wrt predicted upsample XYZ only."""
    import torch
    if not 0<strength<=0.1:
        raise ValueError("invalid correction strength")
    # Karras operates on scaled channels; upstream XYZ scaling is exactly 2.
    with torch.enable_grad():
        clean=prediction[:,:3].detach().requires_grad_(True)
        xyz=torch.cat((base_xyz,clean[0].T/2),dim=0)
        rho=point_support(xyz,physics.problem.shape)
        loss,values,fraction=physics.loss(rho)
        grad,=torch.autograd.grad(loss,clean)
    rms=grad.square().mean().sqrt()
    if not torch.isfinite(grad).all() or not torch.isfinite(loss) or float(rms)<=1e-12:
        raise ArithmeticError("nonfinite or zero point guidance gradient")
    corrected=prediction.detach().clone()
    corrected[:,:3]=(clean.detach()-strength*grad.detach()/rms).clamp(-1,1)
    delta=corrected[:,:3]-prediction[:,:3]
    actual=float(delta.square().mean().sqrt())
    if not actual>0:
        raise ArithmeticError("point correction produced no change")
    return corrected,dict(loss=float(loss.detach()),soft_compliance_by_load=values.detach().tolist(),
        soft_fraction=float(fraction.detach()),gradient_rms=float(rms),correction_rms=actual,
        requested_strength=strength)


def sample_points(models,prompt,seed,steps,physics,*,strength=0.0,guide_calls=2):
    """Reuse official base sampler and Heun integrator, wrap upsample denoiser."""
    import torch
    from point_e.diffusion.configs import DIFFUSION_CONFIGS,diffusion_from_config
    from point_e.diffusion.sampler import PointCloudSampler
    from point_e.diffusion.k_diffusion import GaussianToKarrasDenoiser,get_sigmas_karras,sample_heun
    if not 2<=steps<=64 or not 1<=guide_calls<=2*steps-1 or not 0<=strength<=0.1:
        raise ValueError("invalid sampler settings")
    base,up,_=models
    device=torch.device("cpu")
    base_diff,up_diff=[diffusion_from_config(DIFFUSION_CONFIGS[k]) for k in MODEL_NAMES[:2]]
    torch.manual_seed(seed)
    sampler=PointCloudSampler(device=device,models=[base],diffusions=[base_diff],
        num_points=[1024],aux_channels=["R","G","B"],model_kwargs_key_filter=("texts",),
        guidance_scale=[3.0],use_karras=[True],karras_steps=[steps],
        sigma_min=[1e-3],sigma_max=[120],s_churn=[3])
    with torch.no_grad():
        low=sampler.sample_batch(batch_size=1,model_kwargs={"texts":[prompt]})
        kwargs=up.cached_model_kwargs(1,{"low_res":low})
        sigmas=get_sigmas_karras(steps,1e-3,160,device=device)
        initial=torch.randn(1,6,3072,device=device)*160
        denoiser=GaussianToKarrasDenoiser(up,up_diff)
    if not np.allclose(up_diff.channel_scales[:3],2) or not np.allclose(up_diff.channel_biases[:3],0):
        raise ValueError("upstream XYZ scaling changed")
    base_xyz=low[0,:3].T.detach()
    trace=[]
    total=2*steps-1

    def guided_denoiser(x,sigma):
        with torch.no_grad():
            _,pred=denoiser.denoise(x,sigma,clip_denoised=True,model_kwargs=kwargs)
        row=dict(call=len(trace)+1,sigma=float(sigma[0]),soft_fem_calls=0)
        if strength>0 and row["call"]>total-guide_calls:
            pred,details=correct_prediction(pred,base_xyz,physics,strength)
            row.update(details,soft_fem_calls=1)
        trace.append(row)
        return pred

    with torch.no_grad():
        last=None
        for item in sample_heun(guided_denoiser,initial,sigmas,s_churn=0):
            last=item
        joined=torch.cat([low,up_diff.unscale_channels(last["pred_xstart"])],dim=-1)
        xyz=joined[0,:3].T.cpu().numpy()
    if len(trace)!=total or xyz.shape!=(4096,3) or not np.isfinite(xyz).all():
        raise ArithmeticError("incomplete native sampling")
    return xyz,trace


def run(out,upstream,*,seed=11,steps=8,scale=2,strength=.015,guide_calls=2,
        threads=2,prompt=PROMPT,physicsnemo_check=False):
    import torch
    if not 1<=threads<=16 or not 1<=scale<=4 or seed<0 or not 0<strength<=.1:
        raise ValueError("invalid experiment settings")
    torch.set_num_threads(threads)
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    models,provenance=load_models(upstream,out/"checkpoint-cache")
    physics=SoftElasticity3D()
    save(out/"config.json",dict(provenance=provenance,problem=asdict(PROBLEM),prompt=prompt,
        seed=seed,steps=steps,scale=scale,strength=strength,guide_calls=guide_calls,
        bandwidth=.09,gain=40.0,solid_reference_by_load=physics.reference.tolist(),
        shared_reference_fem=1,soft_load_cases=2))
    official=generate_points(models,prompt,seed,steps)
    np.save(out/"official_points.npy",official)
    results={}
    for name,value in (("unguided",0.),("guided",strength)):
        folder=out/name
        folder.mkdir()
        start=time.monotonic()
        xyz,trace=sample_points(models,prompt,seed,steps,physics,strength=value,guide_calls=guide_calls)
        duration=time.monotonic()-start
        np.save(folder/"points.npy",xyz)
        save(folder/"sampling_trace.json",trace)
        if not value:
            np.testing.assert_allclose(xyz,official,rtol=1e-5,atol=1e-6)
        field=query_sdf(models[-1],xyz,PROBLEM.shape,scale)
        np.save(folder/"sdf.npy",field)
        density=-align_field(field,PROBLEM.shape,scale)
        if min(axial_variation(density))<=1e-7:
            raise ValueError("degenerate aligned native field")
        result=score(folder/"physics",PROBLEM,density,physicsnemo_check=physicsnemo_check)
        result.update(sampling_seconds=duration,upsample_denoiser_calls=len(trace),
            soft_fem_calls=sum(r["soft_fem_calls"] for r in trace),
            final_fem_calls=result["fem_calls"],xyz_axis_variation=np.ptp(xyz,axis=0).tolist())
        results[name]=result
        save(out/"summary.json",results)
    if np.array_equal(np.load(out/"unguided"/"points.npy"),np.load(out/"guided"/"points.npy")):
        raise ArithmeticError("guidance left generated points unchanged")
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--steps",type=int,default=8)
    parser.add_argument("--strength",type=float,default=.015)
    parser.add_argument("--guide-calls",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--scale",type=int,default=2)
    parser.add_argument("--physicsnemo-check",action="store_true")
    args=parser.parse_args()
    print(run(args.out,args.upstream,seed=args.seed,steps=args.steps,strength=args.strength,
        guide_calls=args.guide_calls,threads=args.threads,scale=args.scale,
        physicsnemo_check=args.physicsnemo_check))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
