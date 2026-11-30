"""Official OAT3D interoperability and CPU condition preflight.

The official inference uses CUDA bfloat16, TorchSparse, FlashAttention and CuPy.
Only the official NumPy BNG condition calculation is run on CPU here.
No CPU diffusion, invented outputs, or automatic fallback.
"""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen

import numpy as np

from .engine import save
from .engineering_3d import EngineeringRequest, GeneratedField
from .native_3d import PROBLEM
from .pretrained_oat import sha256_file

UPSTREAM="https://github.com/HongRayChen/OAT3D"
UPSTREAM_SHA="4e422bad14e8ba278dbc4a771c07520bda682168"
WEIGHTS_REPO="ggrayt/OAT3D_weights"
REQUIRED=("architecture.json","normalization.json","dense_dit.safetensors",
    "sparse_dit.safetensors","dense_decoder.safetensors","sparse_decoder.safetensors",
    "support_encoder.safetensors","load_encoder.safetensors","bng_encoder.safetensors")
BNG_OPTIONS=dict(force_reference=1.0,youngs_modulus=1.0,poisson_ratio=.30,
    gamma=.52977353,magnitude_exponent=.125,compute_dtype="float32",
    output_dtype="float32",model_clip=True,sparsity_cutoff=None,return_displacement=False)


def checked_upstream(upstream):
    path=Path(upstream).resolve()
    sha=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if sha!=UPSTREAM_SHA:
        raise ValueError("unexpected official OAT3D source revision")
    if subprocess.check_output(["git","-C",str(path),"status","--porcelain"],text=True).strip():
        raise ValueError("official OAT3D checkout must be clean")
    return path


def native_cases(request):
    """Use one official case per independent AutoMODSIM load vector.

    OAT3D load-object grouping is not a verified independent-compliance objective.
    Preserve separate force directions; a later mean of generated priorities is
    explicitly a controller heuristic, not learned multi-load optimization.
    """
    p=request.problem
    if not all(3<=n<=512 for n in p.shape) or not 0<p.fraction<1:
        raise ValueError("OAT3D requires all dimensions in [3,512] and 0<vf<1")
    if not 0<=request.seed<2**63:
        raise ValueError("OAT3D seed must fit signed int64")
    arrays=request.arrays()
    native=arrays["points_mm"]/p.spacing
    nodes=np.rint(native).astype(np.int32)
    if not np.allclose(native,nodes,rtol=0,atol=1e-8):
        raise ValueError("physical mesh cannot map to native integer nodes")
    fixed=arrays["fixed_dofs"]
    supported=fixed.any(axis=1)
    cases={}
    for axis,forces in zip(request.load_axes,arrays["forces_N"]):
        active=np.any(forces!=0,axis=1)
        if not active.any() or np.any(fixed[active] & (forces[active]!=0)):
            raise ValueError("missing or constrained force components")
        label="load_y" if axis==1 else "load_z"
        cases[label]=dict(dims=np.asarray(p.shape,dtype=np.int32),
            vf=np.asarray(p.fraction,dtype=np.float64),bcs=nodes[supported],
            bc_c=fixed[supported].astype(np.int32),loads=nodes[active],
            load_v=forces[active].astype(np.float32),
            load_indptr=np.asarray([0,int(active.sum())],dtype=np.int32))
    return cases


def export_cases(request,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    cases=native_cases(request)
    entries=[]
    for name,case in cases.items():
        path=out/(name+".npz")
        np.savez_compressed(path,**case)
        entries.append(dict(name=name,file=path.name,sha256=sha256_file(path),
                            resultant_N=case["load_v"].astype(float).sum(axis=0).tolist()))
    record=dict(schema="oat3d.native-boundary-conditions",upstream=UPSTREAM,
        upstream_sha=UPSTREAM_SHA,request_sha256=request.fingerprint(),seed=request.seed,
        cases=entries,load_policy="independent case per FEM RHS; equal mean priority if combined",
        units="native integer grid; force vectors before official normalization")
    save(out/"manifest.json",record)
    return cases,record


def bng_module(upstream):
    # Load the official standalone NumPy module without importing the CUDA stack.
    file=Path(upstream)/"oat3d_inference"/"bng_field.py"
    spec=importlib.util.spec_from_file_location("_automodsim_official_oat3d_bng",file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_preflight(request,upstream,out):
    upstream=checked_upstream(upstream)
    out=Path(out)
    cases,record=export_cases(request,out)
    module=bng_module(upstream)
    fields=[]
    for entry in record["cases"]:
        case=cases[entry["name"]]
        # Matches upstream prepare_case normalization and bng_field_blocks options.
        f=case["load_v"]/np.abs(case["load_v"]).max()
        result=module.solve_balanced_navier_green_sparse(case["dims"],
            case["bcs"].astype(np.int64),case["bc_c"]!=0,
            case["loads"].astype(np.int64),f,backend="numpy",**BNG_OPTIONS)
        field=np.asarray(result["Y_model"]).transpose(2,1,0).copy()
        if field.shape!=request.problem.shape or not np.isfinite(field).all() or np.any((field<0)|(field>1)):
            raise ValueError("invalid official BNG XYZ condition field")
        file=out/(entry["name"]+"_bng_xyz.npy")
        np.save(file,field)
        fields.append(field)
        entry.update(bng_file=file.name,bng_sha256=sha256_file(file),
                     bng_min=float(field.min()),bng_max=float(field.max()))
    record.update(neural_inference=False,bng_backend="official numpy",
                  max_direction_field_difference=float(np.max(np.abs(fields[0]-fields[1]))) if len(fields)==2 else None)
    save(out/"manifest.json",record)
    return record


def remote_manifest(out,revision="main"):
    """Read public Hub metadata only; do not download or redistribute weights."""
    if revision!="main" and not re.fullmatch(r"[a-f0-9]{40}",revision):
        raise ValueError("expected main or exact Hugging Face revision")
    url=f"https://huggingface.co/api/models/{WEIGHTS_REPO}/revision/{revision}?blobs=true"
    with urlopen(url,timeout=45) as response:
        info=json.load(response)
    sha=info["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}",sha):
        raise ValueError("invalid Hub revision")
    files={x["rfilename"]:x for x in info["siblings"]}
    entries=[]
    for name in REQUIRED:
        v=files.get(name)
        if v is None or not isinstance(v.get("size"),int) or v["size"]<=0:
            raise ValueError("missing official file metadata: "+name)
        lfs=v.get("lfs") or {}
        alg,checksum=("sha256",lfs["sha256"]) if lfs.get("sha256") else ("git_blob_sha1",v.get("blobId"))
        if not isinstance(checksum,str) or not re.fullmatch(r"[a-f0-9]{64}" if alg=="sha256" else r"[a-f0-9]{40}",checksum):
            raise ValueError("missing official file checksum: "+name)
        if name.endswith(".safetensors") and alg!="sha256":
            raise ValueError("expected weight content SHA256: "+name)
        entries.append(dict(name=name,bytes=v["size"],algorithm=alg,checksum=checksum))
    record=dict(repository=WEIGHTS_REPO,revision=sha,license=(info.get("cardData") or {}).get("license"),
                metadata_url=url,files=entries,total_bytes=sum(x["bytes"] for x in entries))
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(record,f,indent=2)
    return record


def verify_weights(weights,manifest):
    weights=Path(weights).resolve()
    data=json.loads(Path(manifest).read_text())
    if data["repository"]!=WEIGHTS_REPO or not re.fullmatch(r"[a-f0-9]{40}",data["revision"]):
        raise ValueError("unexpected official weight manifest")
    entries=data["files"]
    if len(entries)!=len(REQUIRED) or {e["name"] for e in entries}!=set(REQUIRED):
        raise ValueError("weight manifest is missing required files")
    checked=[]
    for e in entries:
        path=weights/e["name"]
        if not path.is_file() or path.stat().st_size!=e["bytes"]:
            raise ValueError("missing/truncated weights: "+e["name"])
        if e["algorithm"]=="sha256":
            value=sha256_file(path)
        elif e["algorithm"]=="git_blob_sha1" and e["name"].endswith(".json"):
            value=hashlib.sha1(("blob "+str(e["bytes"])+"\0").encode()+path.read_bytes()).hexdigest()
        else:
            raise ValueError("unsupported checksum: "+e["name"])
        if value!=e["checksum"]:
            raise ValueError("weight checksum mismatch: "+e["name"])
        checked.append(dict(name=e["name"],bytes=e["bytes"],sha256=sha256_file(path) if e["algorithm"]!="sha256" else value))
    return dict(repository=WEIGHTS_REPO,revision=data["revision"],license=data.get("license"),
                manifest_sha256=sha256_file(manifest),models=checked)


def read_density(path,shape,seed):
    with np.load(path,allow_pickle=False) as data:
        if data["seed"].shape!=() or int(data["seed"])!=seed:
            raise ValueError("official output seed mismatch")
        density=np.asarray(data["density"],dtype=np.float32)
    if density.shape!=shape or not np.isfinite(density).all() or np.any((density<0)|(density>1)):
        raise ValueError("official output must be finite native XYZ density in [0,1]")
    return density


class OAT3DBackend:
    name="oat3d"
    engineering_conditioned=True

    def __init__(self,upstream,weights,weight_manifest,gpu_python,*,device="cuda:0",timeout=1800):
        self.upstream=Path(upstream).resolve()
        self.weights=Path(weights).resolve()
        self.manifest=Path(weight_manifest).resolve()
        self.python=Path(gpu_python).absolute()
        if not re.fullmatch(r"cuda(?::[0-9]+)?",device) or timeout<1:
            raise ValueError("official OAT3D requires a CUDA device; no CPU diffusion backend")
        self.device,self.timeout=device,timeout

    def generate(self,request,out):
        upstream=checked_upstream(self.upstream)
        provenance=verify_weights(self.weights,self.manifest)
        out=Path(out).resolve()
        out.mkdir()
        cases,record=export_cases(request,out/"cases")
        args=[str(self.python),str(upstream/"generate.py"),"--case"]
        args.extend(str(out/"cases"/(k+".npz")) for k in cases)
        args.extend(["--weights",str(self.weights),"--out",str(out/"official"),
                     "--device",self.device,"--seed",str(request.seed),"--raw"])
        started=time.monotonic()
        # The official entry point validates CUDA/bfloat16, loads strict safetensors,
        # and produces the actual decoder outputs. Do not mask failures.
        with (out/"inference.log").open("w") as log:
            subprocess.run(args,cwd=upstream,stdout=log,stderr=subprocess.STDOUT,
                           check=True,timeout=self.timeout)
        fields=[]
        for name in cases:
            path=out/"official"/name/f"seed_{request.seed:02d}.npz"
            fields.append(read_density(path,request.problem.shape,request.seed))
        density=np.mean(fields,axis=0,dtype=np.float64)
        np.save(out/"material_priority_xyz.npy",density)
        provenance.update(backend=self.name,engineering_conditioned=True,upstream=UPSTREAM,
            upstream_sha=UPSTREAM_SHA,device=self.device,seconds=time.monotonic()-started,
            raw_decoder=True,dense_steps=10,sparse_steps=10,dense_cfg=5.0,sparse_cfg=2.5,
            condition_usage={"domain":"native grid dims","supports":"native fixed nodes and component mask",
                "loads":"normalized direction and relative force components per load case",
                "target_fraction":"vf","material":"not passed to neural model; official BNG normalized constants",
                "spacing":"native lattice, physical scaling only in final FEM"},
            independent_load_policy="one model inference per RHS; arithmetic mean priority before projection",
            outputs=[dict(case=k,sha256=sha256_file(out/"official"/k/f"seed_{request.seed:02d}.npz")) for k in cases])
        save(out/"provenance.json",provenance)
        return GeneratedField(density,provenance,record["request_sha256"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("preflight")
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--shape",type=int,nargs=3,default=[10,5,4])
    p.add_argument("--fraction",type=float,default=.65)
    p.add_argument("--force",type=float,default=10.)
    a=sub.add_parser("weights-metadata")
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--revision",default="main")
    args=parser.parse_args()
    if args.command=="preflight":
        request=EngineeringRequest(replace(PROBLEM,shape=tuple(args.shape),fraction=args.fraction,force=args.force))
        result=cpu_preflight(request,args.upstream,args.out)
    else:
        result=remote_manifest(args.out,args.revision)
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
