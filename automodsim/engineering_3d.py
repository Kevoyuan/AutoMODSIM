"""Explicit engineering condition packet and native 3D generator contract.

This is an AutoMODSIM interchange format, NOT the OAT3D authors' model format.
The current Point-E backend is a generic text-conditioned prior. The optional
OAT3D adapter uses the pinned official GPU implementation; CPU preflight is separate.
"""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import time
from typing import Protocol

import numpy as np

from .engine import save
from .fem import traction
from .native_3d import (PROBLEM, PROMPT, align_field, axial_variation, generate_points,
                        load_models, query_sdf, score)
from .pretrained_oat import sha256_file
from .problems import Problem, mesh


@dataclass(frozen=True)
class EngineeringRequest:
    """Only supported rectangular end-loaded cantilevers, with one or two loads."""
    problem: Problem = PROBLEM
    seed: int = 11

    def __post_init__(self):
        p = self.problem
        if p.name not in ("cantilever_3d", "multi_load"):
            raise ValueError("supported domains: rectangular cantilever_3d and multi_load")
        if (len(p.shape) != 3 or any(type(n) is not int or n < 2 for n in p.shape)
                or p.shape[0] < 3 or np.prod(p.shape) > 4096):
            raise ValueError("expected bounded XYZ cell grid with at least three axial cells")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid seed")
        if not (all(np.isfinite(v) for v in (p.spacing,p.young,p.poisson,p.density,p.force,p.fraction))
                and p.spacing > 0 and p.young > 0 and -1 < p.poisson < .5
                and p.density > 0 and p.force > 0 and 0 < p.fraction <= 1):
            raise ValueError("invalid material, load or geometry parameters")
        target=int(p.domain().sum()*p.fraction)
        minimum=int(p.pads().sum())+p.shape[0]-2
        if target < minimum:
            raise ValueError("volume cap cannot preserve end pads and a connecting path")

    @property
    def load_axes(self):
        return (1,2) if self.problem.name=="multi_load" else (1,)

    def metadata(self):
        p=self.problem
        return dict(schema="automodsim.engineering_3d.v1",problem=asdict(p),
                    seed=self.seed,axis_order="XYZ",length_unit="mm",force_unit="N",
                    young_unit="MPa",density_unit="kg/mm^3",
                    load_labels=["-Y" if a==1 else "-Z" for a in self.load_axes],
                    load_array_order="load_case,node,xyz",
                    fixed_array_order="node,xyz",target_cells=int(p.domain().sum()*p.fraction),
                    cell_center_origin_mm=[p.spacing/2]*3,cell_spacing_mm=p.spacing,
                    condition_scope="rectangular full-face x=0 clamp and x=L distributed loads")

    def arrays(self):
        p=self.problem
        domain,pads=p.domain(),p.pads()
        points,cells,owners=mesh(domain,p.spacing)
        fixed=np.repeat((points[:,0]==0)[:,None],3,axis=1)
        forces=np.stack([traction(points,cells,-p.force,a).reshape(-1,3)
                         for a in self.load_axes])
        return dict(domain=domain,mandatory_pads=pads,points_mm=points,cells=cells,
                    owners=owners,fixed_dofs=fixed,forces_N=forces)

    def fingerprint(self):
        """Hash semantic condition data, independent of NPZ timestamps."""
        h=hashlib.sha256(json.dumps(self.metadata(),sort_keys=True).encode())
        for name,value in sorted(self.arrays().items()):
            x=np.ascontiguousarray(value)
            h.update(name.encode())
            h.update(str(x.dtype).encode())
            h.update(str(x.shape).encode())
            h.update(x.tobytes())
        return h.hexdigest()


def export_request(request,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"conditions.npz",**request.arrays())
    meta=request.metadata()
    meta.update(condition_sha256=request.fingerprint(),
                npz_sha256=sha256_file(out/"conditions.npz"))
    save(out/"conditions.json",meta)
    return meta


@dataclass
class GeneratedField:
    """Native XYZ material priority, larger values indicate preferred material."""
    density: np.ndarray
    provenance: dict
    condition_sha256: str


class Generator3D(Protocol):
    """Backend-specific adapters must report actual conditioning capabilities."""
    name: str
    engineering_conditioned: bool

    def generate(self,request: EngineeringRequest,out: Path) -> GeneratedField:
        ...


class PointEBackend:
    name="point-e"
    engineering_conditioned=False

    def __init__(self,upstream,*,prompt=PROMPT,steps=8,scale=2,threads=2):
        if not 2<=steps<=64 or not 1<=scale<=4 or not 1<=threads<=16 or not prompt.strip():
            raise ValueError("invalid Point-E generation settings")
        self.upstream=Path(upstream).resolve()
        self.prompt,self.steps,self.scale,self.threads=prompt,steps,scale,threads

    def generate(self,request,out):
        import torch
        torch.set_num_threads(self.threads)
        out.mkdir()
        t=time.monotonic()
        models,provenance=load_models(self.upstream,out/"checkpoint-cache")
        load_seconds=time.monotonic()-t
        t=time.monotonic()
        points=generate_points(models,self.prompt,request.seed,self.steps)
        np.save(out/"native_points.npy",points)
        field=query_sdf(models[-1],points,request.problem.shape,self.scale)
        np.save(out/"native_sdf_xyz.npy",field)
        density=-align_field(field,request.problem.shape,self.scale)
        provenance.update(backend=self.name,engineering_conditioned=False,
                          condition_usage={"seed":"sampling","shape":"SDF rasterization",
                              "forces":"not consumed by neural model",
                              "fixed_dofs":"not consumed by neural model",
                              "target_fraction":"not consumed by neural model",
                              "material":"not consumed by neural model"},
                          prompt=self.prompt,steps_per_stage=self.steps,scale=self.scale,
                          model_load_seconds=load_seconds,generation_seconds=time.monotonic()-t)
        return GeneratedField(density,provenance,request.fingerprint())


def make_backend(name,*,upstream=None,weights=None,weight_manifest=None,
                 gpu_python=None,device="cuda:0",timeout=1800,**kwargs):
    if name=="oat3d":
        from .oat3d_backend import OAT3DBackend
        if any(x is None for x in (upstream,weights,weight_manifest,gpu_python)):
            raise RuntimeError("OAT3D requires pinned upstream, weights, weight manifest and GPU Python; no fallback")
        return OAT3DBackend(upstream,weights,weight_manifest,gpu_python,
                            device=device,timeout=timeout)
    if name!="point-e":
        raise ValueError(f"unknown generator: {name}")
    if upstream is None:
        raise ValueError("Point-E requires the pinned upstream checkout")
    return PointEBackend(upstream,**kwargs)


def evaluate_generated(request,generated,out,*,physicsnemo_check=False):
    """Evaluate native field with the fixed independent volumetric FEM."""
    if generated.condition_sha256!=request.fingerprint():
        raise ValueError("generator result does not match the engineering request")
    density=np.asarray(generated.density,dtype=float)
    if density.shape!=request.problem.shape or not np.isfinite(density).all():
        raise ValueError("invalid XYZ material-priority field")
    if min(axial_variation(density))<=1e-7:
        raise ValueError("field must have nonconstant variation along each axis")
    result=score(Path(out),request.problem,density,physicsnemo_check=physicsnemo_check)
    if not result["metrics"]["feasible"]:
        raise ArithmeticError("independent physics evaluation failed")
    return result


def run(request,backend,out,*,allow_generic=False,physicsnemo_check=False):
    if not backend.engineering_conditioned and not allow_generic:
        raise ValueError("generic generator requires explicit allow_generic; not engineering-conditioned")
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    packet=export_request(request,out/"request")
    generated=backend.generate(request,out/"generation")
    if generated.provenance.get("engineering_conditioned") is not backend.engineering_conditioned:
        raise ValueError("backend conditioning provenance mismatch")
    save(out/"config.json",dict(request=packet,provenance=generated.provenance,
                                backend=backend.name,physicsnemo_check=physicsnemo_check))
    result=evaluate_generated(request,generated,out/"neural",physicsnemo_check=physicsnemo_check)
    random=np.random.default_rng(request.seed).random(request.problem.shape)
    baseline=score(out/"random",request.problem,random,physicsnemo_check=physicsnemo_check)
    summary=dict(backend=backend.name,engineering_conditioned=backend.engineering_conditioned,
                 condition_sha256=request.fingerprint(),neural=result,random=baseline)
    save(out/"summary.json",summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--backend",choices=("export","point-e","oat3d"),default="export")
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--weight-manifest",type=Path)
    parser.add_argument("--gpu-python",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--timeout",type=int,default=1800)
    parser.add_argument("--case",choices=("cantilever_3d","multi_load"),default="multi_load")
    parser.add_argument("--shape",type=int,nargs=3,default=[10,5,4])
    parser.add_argument("--fraction",type=float,default=.65)
    parser.add_argument("--spacing",type=float,default=1.)
    parser.add_argument("--force",type=float,default=10.)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--steps",type=int,default=8)
    parser.add_argument("--scale",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--prompt",default=PROMPT)
    parser.add_argument("--allow-generic",action="store_true")
    parser.add_argument("--physicsnemo-check",action="store_true")
    args=parser.parse_args()
    request=EngineeringRequest(replace(PROBLEM,name=args.case,shape=tuple(args.shape),
        spacing=args.spacing,fraction=args.fraction,force=args.force),args.seed)
    if args.backend=="export":
        result=export_request(request,args.out)
    else:
        backend=make_backend(args.backend,upstream=args.upstream,prompt=args.prompt,
            steps=args.steps,scale=args.scale,threads=args.threads,weights=args.weights,
            weight_manifest=args.weight_manifest,gpu_python=args.gpu_python,device=args.device,
            timeout=args.timeout)
        result=run(request,backend,args.out,allow_generic=args.allow_generic,
                   physicsnemo_check=args.physicsnemo_check)
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
