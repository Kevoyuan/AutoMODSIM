"""Native 3D Point-E research bridge: point diffusion -> neural SDF -> 3D FEM.

Point-E is a generic text-conditioned shape prior, not an engineering-conditioned
topology optimizer. Its original 3D output is retained separately from the
constraint projection. There is no 2D image extrusion or training.
"""
import argparse
from contextlib import contextmanager
from importlib import metadata
import platform
from dataclasses import asdict, replace
import heapq
import json
import re
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .engine import save
from .fem import evaluate
from .problems import CASES, validate
from .pretrained_oat import sha256_file

UPSTREAM = "https://github.com/openai/point-e"
UPSTREAM_SHA = "fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f"
MODEL_NAMES = ("base40M-textvec", "upsample", "sdf")
# Reviewed release evidence, not trust-on-first-use. Both fresh flagship stages
# (run 46403819521, artifact 15372282058) recorded exactly these three files.
CHECKPOINT_SOURCE = "https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521/artifacts/15372282058"
CHECKPOINT_MANIFEST = {
    "base40M-textvec": ("https://openaipublic.azureedge.net/main/point-e/base_40m_textvec.pt",
        161385413, "c01c13df8f2f6ebdc4daf360625350a3715e7cd3ed4ac93e577f9f1958bfccc4"),
    "upsample": ("https://openaipublic.azureedge.net/main/point-e/upsample_40m.pt",
        161934137, "07881c369ee0bef1a45b8ff1f464626a099a6023eef4197e4a445f5dce37ed20"),
    "sdf": ("https://openaipublic.azureedge.net/main/point-e/sdf.pt",
        37988721, "fb57517e81dfc8ecb78d4ab8a75175cd27a6b0cf399800da751cc651add94d30"),
}
# The CLIP code revision is independently recorded in the flagship install log.
# Its official source supplies the weight SHA256 in each immutable download URL.
CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
CLIP_SOURCE = "https://github.com/openai/CLIP"
CLIP_MANIFEST = {
    "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
}
PROBLEM = replace(CASES["multi_load"], fraction=0.65)
PROMPT = "a metal rectangular support bracket with holes"


def grid_coordinates(shape, scale):
    """XYZ-indexed cell centers in model coordinates, not a 2D slice stack."""
    if len(shape) != 3 or min(shape) < 1 or scale < 1:
        raise ValueError("expected positive three-dimensional grid and scale")
    axes = [(np.arange(n*scale, dtype=np.float32)+0.5)/(n*scale)-0.5
            for n in shape]
    return np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)


def align_field(field, shape, scale):
    field = np.asarray(field, dtype=float)
    nx,ny,nz = shape
    if field.shape != (nx*scale,ny*scale,nz*scale) or not np.isfinite(field).all():
        raise ValueError("expected finite XYZ signed-distance field")
    return field.reshape(nx,scale,ny,scale,nz,scale).mean(axis=(1,3,5))


def axial_variation(field):
    """Report maximum variation between adjacent slices along each axis."""
    field = np.asarray(field,dtype=float)
    return [float(np.max(np.abs(np.diff(field,axis=i)))) if field.shape[i]>1 else 0.0
            for i in range(3)]


def connected_projection_3d(problem, density):
    """Deterministic 6-neighbor path and density-ranked growth at exact volume."""
    density = np.asarray(density,dtype=float)
    domain,pads = problem.domain(),problem.pads()
    if (domain.ndim != 3 or density.shape != domain.shape or
            not np.isfinite(density).all() or not domain.all()):
        raise ValueError("expected finite rectangular 3D density")
    target = int(domain.sum()*problem.fraction)
    if target < int(pads.sum())+max(0,domain.shape[0]-2) or target > domain.sum():
        raise ValueError("infeasible discrete volume budget")
    priority = (density-density.min())/max(float(np.ptp(density)),1e-12)

    def neighbors(p):
        for axis in range(3):
            for delta in (-1,1):
                q=list(p)
                q[axis]+=delta
                q=tuple(q)
                if all(0<=v<n for v,n in zip(q,domain.shape)):
                    yield q

    starts=[tuple(p) for p in np.argwhere(pads) if p[0]==0]
    dist={p:0.0 for p in starts}
    parent={}
    queue=[(0.0,p) for p in starts]
    heapq.heapify(queue)
    end=None
    while queue:
        cost,p=heapq.heappop(queue)
        if cost!=dist[p]:
            continue
        if p[0]==domain.shape[0]-1:
            end=p
            break
        for q in neighbors(p):
            new=cost+1.01-priority[q]
            if new<dist.get(q,float("inf")):
                dist[q],parent[q]=new,p
                heapq.heappush(queue,(new,q))
    if end is None:
        raise ValueError("no connected pad path")
    mask=pads.copy()
    while end in parent:
        mask[end]=True
        end=parent[end]
    count=int(mask.sum())
    if count>target:
        # The unconstrained density-preferred route can detour. For a full
        # rectangular domain every straight axial column is a minimum-cell
        # route. Preserve the existing route whenever it fits; otherwise
        # choose the highest-priority minimum route, with deterministic ties.
        yz=min(np.ndindex(domain.shape[1:]),
               key=lambda p:(-float(priority[1:-1,p[0],p[1]].sum()),p))
        mask=pads.copy()
        mask[:,yz[0],yz[1]]=True
        count=int(mask.sum())
        if count>target:
            raise ValueError("volume cap cannot connect end pads")
    while count<target:
        frontier={q for p in map(tuple,np.argwhere(mask))
                  for q in neighbors(p) if not mask[q]}
        if not frontier:
            raise ValueError("no growth frontier")
        chosen=min(frontier,key=lambda p:(-priority[p],p))
        mask[chosen]=True
        count+=1
    return validate(problem,mask)


def verify_checkpoint(name,url,path):
    """Reject unexpected source/bytes/hash before constructing or loading a model."""
    expected=CHECKPOINT_MANIFEST.get(name)
    if expected is None or url!=expected[0]:
        raise ValueError("unapproved Point-E checkpoint URL or name: "+str(name))
    path=Path(path)
    if not path.is_file() or path.stat().st_size!=expected[1]:
        raise ValueError("Point-E checkpoint size mismatch: "+name)
    digest=sha256_file(path)
    if digest!=expected[2]:
        raise ValueError("Point-E checkpoint SHA256 mismatch: "+name)
    return dict(name=name,url=url,bytes=expected[1],sha256=digest,
                expected_sha256=expected[2],verified=True)


def validate_checkpoint_provenance(provenance):
    """Check archived metadata against current trusted pins, not archive authenticity.

    Historical pre-manifest studies are intentionally replayed at their own
    revision; do not upgrade their recorded evidence retroactively.
    """
    if not isinstance(provenance, dict) or provenance.get("checkpoint_manifest_source") != CHECKPOINT_SOURCE:
        raise ValueError("unverified legacy checkpoint provenance; replay at the original release revision")
    if provenance.get("upstream") != UPSTREAM or provenance.get("upstream_sha") != UPSTREAM_SHA:
        raise ValueError("unexpected archived Point-E source revision")
    models = provenance.get("models")
    if (not isinstance(models, list) or not all(isinstance(m, dict) for m in models)
            or [m.get("name") for m in models] != list(MODEL_NAMES)):
        raise ValueError("incomplete archived Point-E model manifest")
    for model in models:
        url, size, digest = CHECKPOINT_MANIFEST[model["name"]]
        if (model.get("url") != url or type(model.get("bytes")) is not int
                or model["bytes"] != size or model.get("sha256") != digest
                or model.get("expected_sha256") != digest or model.get("verified") is not True):
            raise ValueError("archived Point-E checkpoint mismatch: " + model["name"])
    clip = provenance.get("clip")
    if (not isinstance(clip, dict) or clip.get("upstream") != CLIP_SOURCE
            or clip.get("revision") != CLIP_REVISION
            or not isinstance(clip.get("tokenizer_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", clip["tokenizer_sha256"])):
        raise ValueError("invalid archived CLIP provenance")
    models = clip.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("missing archived CLIP weights")
    seen = set()
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("invalid archived CLIP model")
        name = model.get("name")
        if not isinstance(name, str) or name in seen or name not in CLIP_MANIFEST:
            raise ValueError("unexpected or repeated archived CLIP model")
        url = CLIP_MANIFEST[name]
        digest = url.split("/")[-2]
        if (model.get("url") != url or model.get("sha256") != digest
                or model.get("expected_sha256") != digest or model.get("verified") is not True
                or type(model.get("bytes")) is not int or model["bytes"] <= 0):
            raise ValueError("archived CLIP checkpoint mismatch: " + name)
        seen.add(name)


def verified_clip_distribution():
    """Require the official pinned CLIP VCS installation, not a same-name package."""
    dist=metadata.distribution("clip")
    direct=json.loads(dist.read_text("direct_url.json") or "{}")
    if (direct.get("url") not in (CLIP_SOURCE,CLIP_SOURCE+".git")
            or direct.get("vcs_info",{}).get("vcs")!="git"
            or direct.get("vcs_info",{}).get("commit_id")!=CLIP_REVISION):
        raise ValueError("install official CLIP at pinned revision "+CLIP_REVISION)
    return dist


@contextmanager
def guard_clip_load(clip,impl,cache):
    """Guard Point-E's lazy CLIP load, verifying bytes before upstream deserialization.

    Point-E uses clip.load during construction. This scoped adapter is intended
    for the existing single-threaded model construction path, not concurrent
    calls into the same Python process.
    """
    original=clip.load
    used={}
    def load(name,*args,download_root=None,**kwargs):
        url=CLIP_MANIFEST.get(name)
        if url is None or impl._MODELS.get(name)!=url:
            raise ValueError("unapproved CLIP model or URL: "+str(name))
        expected=url.split("/")[-2]
        path=Path(impl._download(url,str(download_root or cache)))
        actual=sha256_file(path)
        if actual!=expected:
            raise ValueError("CLIP checkpoint SHA256 mismatch: "+name)
        record=dict(name=name,url=url,bytes=path.stat().st_size,sha256=actual,
                    expected_sha256=expected,verified=True)
        result=original(str(path),*args,download_root=download_root,**kwargs)
        used[name]=record
        return result
    clip.load=load
    try:
        yield used
    finally:
        clip.load=original


def checked_model(name,device,cache):
    import torch
    from point_e.models.configs import MODEL_CONFIGS,model_from_config
    from point_e.models.download import MODEL_PATHS,fetch_file_cached
    url=MODEL_PATHS[name]
    if name not in CHECKPOINT_MANIFEST or url!=CHECKPOINT_MANIFEST[name][0]:
        raise ValueError("unapproved Point-E checkpoint URL or name: "+name)
    path=Path(fetch_file_cached(url,cache_dir=str(cache),progress=True))
    provenance=verify_checkpoint(name,url,path)
    model=model_from_config(MODEL_CONFIGS[name],device)
    # Official upstream publishes PyTorch state dicts, not safetensors.
    # Do not permit arbitrary pickle code execution or an unsafe fallback.
    state=torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(state,strict=True)
    model.eval().requires_grad_(False)
    provenance["parameters"]=sum(p.numel() for p in model.parameters())
    return model,provenance


def load_models(upstream,cache):
    import torch
    root=Path(upstream).resolve()
    actual=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if actual!=UPSTREAM_SHA:
        raise ValueError("unexpected Point-E source revision")
    if subprocess.check_output(["git","-C",str(root),"status","--porcelain"],text=True).strip():
        raise ValueError("Point-E source checkout must be clean")
    sys.path.insert(0,str(root))
    device=torch.device("cpu")
    clip_dist=verified_clip_distribution()
    import clip
    from clip import clip as clip_impl
    if Path(clip.__file__).resolve()!=Path(clip_dist.locate_file("clip/__init__.py")).resolve():
        raise ValueError("imported CLIP does not match pinned distribution")
    tokenizer=Path(clip.__file__).parent/"bpe_simple_vocab_16e6.txt.gz"
    tokenizer_hash=sha256_file(tokenizer)
    models,meta=[],[]
    with guard_clip_load(clip,clip_impl,Path(cache)/"clip") as used:
        for name in MODEL_NAMES:
            model,provenance=checked_model(name,device,cache)
            models.append(model)
            meta.append(provenance)
    if not used:
        raise ValueError("expected Point-E CLIP dependency was not observed")
    return models,dict(upstream=UPSTREAM,upstream_sha=actual,device="cpu",models=meta,
        checkpoint_manifest_source=CHECKPOINT_SOURCE,
        clip=dict(upstream=CLIP_SOURCE,revision=CLIP_REVISION,
                  tokenizer_sha256=tokenizer_hash,models=[used[k] for k in sorted(used)]),
        runtime=dict(python=platform.python_version(),torch=str(torch.__version__),
            numpy=np.__version__,packages={k:metadata.version(k) for k in
                ("torchvision","scipy","clip","ftfy","regex","packaging","pillow")}))


def generate_points(models,prompt,seed,steps):
    import torch
    from point_e.diffusion.configs import DIFFUSION_CONFIGS,diffusion_from_config
    from point_e.diffusion.sampler import PointCloudSampler
    base,up,_=models
    sampler=PointCloudSampler(
        device=torch.device("cpu"),models=[base,up],
        diffusions=[diffusion_from_config(DIFFUSION_CONFIGS[k]) for k in MODEL_NAMES[:2]],
        num_points=[1024,3072],aux_channels=["R","G","B"],
        guidance_scale=[3.0,0.0],model_kwargs_key_filter=("texts",""),
        karras_steps=[steps,steps])
    torch.manual_seed(seed)
    with torch.no_grad():
        samples=sampler.sample_batch(batch_size=1,model_kwargs={"texts":[prompt]})
        pc=sampler.output_to_point_clouds(samples)[0]
    xyz=np.asarray(pc.coords,dtype=np.float32)
    if xyz.shape!=(4096,3) or not np.isfinite(xyz).all() or np.min(np.ptp(xyz,axis=0))<=1e-6:
        raise ValueError("invalid or degenerate native point cloud")
    return xyz


def query_sdf(model,xyz,shape,scale):
    import torch
    grid=grid_coordinates(shape,scale)
    coords=grid.reshape(-1,3)
    with torch.no_grad():
        encoded=model.encode_point_clouds(torch.from_numpy(xyz.T.copy())[None])
        chunks=[]
        for start in range(0,len(coords),256):
            x=torch.from_numpy(coords[start:start+256].T.copy())[None]
            chunks.append(model(x,encoded=encoded)[0].cpu().numpy())
    field=np.concatenate(chunks).reshape(grid.shape[:-1])
    if not np.isfinite(field).all() or min(axial_variation(field))<=1e-7:
        raise ValueError("SDF lacks finite independent XYZ variation")
    return field


def score(out,problem,density,*,physicsnemo_check=False):
    out.mkdir()
    np.save(out/"density.npy",density)
    mask=connected_projection_3d(problem,density)
    metrics,fields=evaluate(problem,mask)
    np.savez_compressed(out/"fem_3d.npz",**fields)
    result=dict(fem_calls=1,projected_cells=int(mask.sum()),metrics=metrics,
                mask_axis_variation=axial_variation(mask))
    if physicsnemo_check:
        from .optional import mesh_measure
        volume=mesh_measure(fields["points"],fields["cells"])
        if not np.isclose(volume,metrics["volume_mm3"]):
            raise ArithmeticError("PhysicsNeMo volume mismatch")
        result["physicsnemo_mesh_volume_mm3"]=volume
    save(out/"metrics.json",result)
    return result


def run(out,upstream,*,seed=11,steps=8,scale=2,threads=2,prompt=PROMPT,physicsnemo_check=False):
    import torch
    if not 2<=steps<=64 or not 1<=scale<=4 or not 1<=threads<=16 or seed<0 or not prompt.strip():
        raise ValueError("invalid sampling resource or prompt")
    torch.set_num_threads(threads)
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    models,provenance=load_models(upstream,out/"checkpoint-cache")
    save(out/"config.json",dict(provenance=provenance,prompt=prompt,seed=seed,
        karras_steps_per_stage=steps,scale=scale,problem=asdict(PROBLEM),
        model_load_seconds=time.monotonic()-started,
        coordinate_mapping="axis-normalized XYZ model cube to rectangular physical domain",
        model_use="generic shape prior; engineering loads imposed only during projection/evaluation"))
    started=time.monotonic()
    xyz=generate_points(models,prompt,seed,steps)
    generation=time.monotonic()-started
    np.save(out/"native_points.npy",xyz)
    started=time.monotonic()
    field=query_sdf(models[-1],xyz,PROBLEM.shape,scale)
    sdf_seconds=time.monotonic()-started
    np.save(out/"native_sdf_xyz.npy",field)
    # Use signed-distance ordering, not a claim that the postprocessed body
    # equals the model's zero level set. Negative SDF is the material priority.
    density=-align_field(field,PROBLEM.shape,scale)
    if min(axial_variation(density))<=1e-7:
        raise ValueError("aligned field lost native three-dimensional variation")
    neural=score(out/"neural",PROBLEM,density,physicsnemo_check=physicsnemo_check)
    random=score(out/"random",PROBLEM,np.random.default_rng(seed).random(PROBLEM.shape),
                 physicsnemo_check=physicsnemo_check)
    result=dict(points=int(len(xyz)),native_field_shape=list(field.shape),
        raw_axis_variation=axial_variation(field),aligned_axis_variation=axial_variation(density),
        raw_zero_crossing=bool(field.min()<0<field.max()),generation_seconds=generation,
        sdf_seconds=sdf_seconds,neural=neural,random=random)
    save(out/"summary.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=11)
    parser.add_argument("--steps",type=int,default=8)
    parser.add_argument("--scale",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--prompt",default=PROMPT)
    parser.add_argument("--physicsnemo-check",action="store_true")
    args=parser.parse_args()
    result=run(args.out,args.upstream,seed=args.seed,steps=args.steps,scale=args.scale,
               threads=args.threads,prompt=args.prompt,physicsnemo_check=args.physicsnemo_check)
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
