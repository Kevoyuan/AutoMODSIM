"""Native three-dimensional fixed-pool autoresearch.

Research changes two restricted numerical ranking rules. The controller freezes
real generated fields, owns the connected projection and exact 3D FEM budget,
and records all evidence. No 2D slices, fake inference, or training.
"""
import argparse
import ast
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from .engine import PACKAGE, save, time_limit
from .fem import evaluate
from .local_editor import expression, finite_score, infer, MODEL_ID, MODEL_REVISION
from .native_3d import (PROBLEM, UPSTREAM_SHA, MODEL_NAMES, align_field, axial_variation,
                        connected_projection_3d)
from .pretrained_oat import sha256_file
from .problems import validate

RANK_NAMES=("proxy","neural","guided","min_width","roughness")
SWAP_NAMES=("remove_energy","add_energy","remove_x","add_x","distance",
            "min_width","roughness","remove_width","add_width")
GEOMETRY_NAMES={"remove_x","add_x","distance","min_width","roughness","remove_width","add_width"}
BASELINES={
    "random":dict(rank="1 - (1 - neural)",swap="remove_energy - add_energy"),
    "unguided":dict(rank="1 - neural + 2 * guided",swap="remove_energy - add_energy"),
    "guided":dict(rank="1 - guided",swap="remove_energy - add_energy"),
    "mixed":dict(rank="proxy",swap="remove_energy - add_energy"),
}
BUDGET=2


def fingerprints():
    return {name:sha256_file(PACKAGE/name) for name in (
        "native_research.py","native_3d.py","native_guidance.py","local_editor.py",
        "fem.py","problems.py","engine.py")}


def digest(mask):
    return hashlib.sha256(np.asarray(mask,dtype=np.uint8).tobytes()).hexdigest()


def sectional_proxy(mask):
    """Approximate dual-axis bending flexibility; not a FEM solve."""
    nx,ny,nz=mask.shape
    yy,zz=np.meshgrid(np.arange(ny)+.5,np.arange(nz)+.5,indexing="ij")
    widths=[]
    proxy=0.
    for i,section in enumerate(mask):
        y,z=yy[section],zz[section]
        if len(y)==0:
            raise ValueError("empty cross section")
        widths.append(len(y)/(ny*nz))
        iy=np.sum((z-z.mean())**2)+len(z)/12
        iz=np.sum((y-y.mean())**2)+len(y)/12
        # Both bending load directions, relative to a solid rectangle.
        iy0=ny*nz**3/12
        iz0=nz*ny**3/12
        proxy+=(nx-i-.5)**2*(iy0/iy+iz0/iz)
    proxy/=2*sum((nx-i-.5)**2 for i in range(nx))
    interior=np.array(widths[1:-1])
    return float(proxy),float(interior.min()),float(np.mean(np.abs(np.diff(widths))))


def make_candidate(kind,field):
    if kind not in ("random","unguided","guided"):
        raise ValueError("unknown candidate origin")
    mask=connected_projection_3d(PROBLEM,field)
    proxy,width,rough=sectional_proxy(mask)
    return dict(kind=kind,mask=mask,proxy=proxy,min_width=width,roughness=rough)


def load_studies(studies,out):
    """Validate archived native point/SDF studies and freeze their candidate fields."""
    groups={}
    manifest=[]
    out.mkdir()
    for path in map(Path,studies):
        config=json.loads((path/"config.json").read_text())
        summary=json.loads((path/"summary.json").read_text())
        p=config["provenance"]
        seed=config["seed"]
        if (type(seed) is not int or seed<0 or seed in groups
            or p["upstream_sha"]!=UPSTREAM_SHA or
            [m["name"] for m in p["models"]]!=list(MODEL_NAMES)
            or any(not re.fullmatch(r"[a-f0-9]{64}",m["sha256"]) for m in p["models"])
            or config["problem"]!=json.loads(json.dumps(asdict(PROBLEM)))):
            raise ValueError("invalid or duplicate native study")
        if manifest and (p!=manifest[0]["provenance"] or any(config[k]!=manifest[0]["settings"][k]
                    for k in ("steps","scale","strength","guide_calls","prompt"))):
            raise ValueError("studies must use same model and sampling settings")
        folder=out/str(seed)
        folder.mkdir()
        entries=[]
        candidates=[]
        for kind in ("unguided","guided"):
            source=path/kind
            xyz=np.load(source/"points.npy",allow_pickle=False)
            raw=np.load(source/"sdf.npy",allow_pickle=False)
            if (xyz.shape!=(4096,3) or not np.isfinite(xyz).all() or
                min(np.ptp(xyz,axis=0))<=1e-6 or min(axial_variation(raw))<=1e-7):
                raise ValueError("invalid native generation evidence")
            row=summary[kind]
            if (not row["metrics"]["feasible"] or row["final_fem_calls"]!=1
                or row["soft_fem_calls"]!=(0 if kind=="unguided" else config["guide_calls"])):
                raise ValueError("incomplete native generation study")
            field=-align_field(raw,PROBLEM.shape,config["scale"])
            if not np.array_equal(field,np.load(source/"physics"/"density.npy",allow_pickle=False)):
                raise ValueError("native density alignment mismatch")
            candidate=make_candidate(kind,field)
            with np.load(source/"physics"/"fem_3d.npz",allow_pickle=False) as fields:
                if not np.array_equal(candidate["mask"],fields["mask"]):
                    raise ValueError("native projection mismatch")
            candidates.append(candidate)
            np.save(folder/(kind+"_points.npy"),xyz)
            np.save(folder/(kind+"_sdf.npy"),raw)
            np.save(folder/(kind+"_density.npy"),field)
            entries.append(dict(kind=kind,points_sha256=sha256_file(folder/(kind+"_points.npy")),
                sdf_sha256=sha256_file(folder/(kind+"_sdf.npy")),density_sha256=sha256_file(folder/(kind+"_density.npy")),
                mask_sha256=digest(candidate["mask"]),generation_soft_fem_calls=row["soft_fem_calls"],
                prior_final_fem_calls=1))
        if np.array_equal(np.load(folder/"guided_points.npy"),np.load(folder/"unguided_points.npy")):
            raise ValueError("guided point output did not change")
        field=np.random.default_rng(seed).random(PROBLEM.shape)
        candidate=make_candidate("random",field)
        candidates.append(candidate)
        np.save(folder/"random_density.npy",field)
        entries.append(dict(kind="random",density_sha256=sha256_file(folder/"random_density.npy"),
                            mask_sha256=digest(candidate["mask"])))
        for candidate in candidates:
            np.save(folder/(candidate["kind"]+"_mask.npy"),candidate["mask"])
        groups[seed]=candidates
        manifest.append(dict(seed=seed,source_config_sha256=sha256_file(path/"config.json"),
            source_summary_sha256=sha256_file(path/"summary.json"),provenance=p,
            settings={k:config[k] for k in ("steps","scale","strength","guide_calls","prompt")},
            entries=entries))
    if not groups:
        raise ValueError("require at least one completed native guidance study")
    save(out/"manifest.json",manifest)
    return groups,manifest


def policy(spec):
    if not isinstance(spec,dict) or set(spec)!={"rank","swap"}:
        raise ValueError("expected rank and swap formulas")
    return dict(rank=expression(spec["rank"],RANK_NAMES),swap=expression(spec["swap"],SWAP_NAMES))


def parse_response(raw):
    raw=re.sub(r";\s*(?=(?:\*\*)?(?:HYPOTHESIS|RANK|SWAP)(?:\*\*)?\s*:)", "\n",raw,flags=re.I)
    fields={}
    for line in raw.splitlines():
        match=re.match(r"^\s*(?:\*\*)?(HYPOTHESIS|RANK|SWAP)(?:\*\*)?\s*:\s*(.*)$",line,re.I)
        if match:
            name,value=match.groups()
            name=name.upper()
            if name in fields:
                raise ValueError("duplicate response field")
            fields[name]=value.strip().strip("*` ")
    if set(fields)!={"HYPOTHESIS","RANK","SWAP"} or not fields["HYPOTHESIS"]:
        raise ValueError("expected HYPOTHESIS, RANK and SWAP")
    # The small model sometimes repeats the label as a simple assignment.
    # Strip exactly that label, then apply the original arithmetic AST guard.
    # Never accept arbitrary assignment statements or modify the expression.
    for name in ("RANK", "SWAP"):
        fields[name]=re.sub(r"^"+name.lower()+r"\s*=\s*(?!=)", "",fields[name],count=1,flags=re.I)
    return fields["HYPOTHESIS"][:1000],policy(dict(rank=fields["RANK"],swap=fields["SWAP"]))


def parse_swap_response(raw, frozen_rank):
    """Only the live swap expression is mutable; the selector is controller-owned."""
    raw=re.sub(r";\s*(?=(?:\*\*)?(?:HYPOTHESIS|SWAP)(?:\*\*)?\s*:)", "\n",raw,flags=re.I)
    fields={}
    for line in raw.splitlines():
        match=re.match(r"^\s*(?:\*\*)?(HYPOTHESIS|SWAP)(?:\*\*)?\s*:\s*(.*)$",line,re.I)
        if match:
            name,value=match.groups()
            name=name.upper()
            if name in fields:
                raise ValueError("duplicate response field")
            fields[name]=value.strip().strip("*"+chr(96)+" ")
    if set(fields)!={"HYPOTHESIS","SWAP"} or not fields["HYPOTHESIS"]:
        raise ValueError("expected HYPOTHESIS and SWAP")
    swap=re.sub(r"^swap\s*=\s*(?!=)", "",fields["SWAP"],count=1,flags=re.I)
    spec=policy(dict(rank=frozen_rank,swap=swap))
    names={node.id for node in ast.walk(ast.parse(spec["swap"],mode="eval"))
           if isinstance(node,ast.Name)}
    if not names & {"remove_energy","add_energy"}:
        raise ValueError("live swap must use an energy feature")
    if not names & GEOMETRY_NAMES:
        raise ValueError("live swap must use at least one geometry feature")
    return fields["HYPOTHESIS"][:1000],spec


def callable_formula(value,names):
    code=compile(expression(value,names),"<research_formula>","eval")
    return lambda *args: eval(code,{"__builtins__":{},"abs":abs,"min":min,"max":max},dict(zip(names,args)))


def select(candidates,rank):
    scored=[]
    for c in candidates:
        value=finite_score(rank,(c["proxy"],int(c["kind"]!="random"),int(c["kind"]=="guided"),
                                c["min_width"],c["roughness"]))
        if math.isfinite(value):
            scored.append((value,c["kind"],c))
    if not scored:
        raise ValueError("no finite candidate rank")
    return min(scored,key=lambda x:(x[0],x[1]))[2]


def swap_material(mask,energy,swap):
    """Rank actual 3D occupied/empty cell pairs using average dual-load energy."""
    if mask.shape!=PROBLEM.shape or energy.shape!=mask.shape or not np.isfinite(energy).all():
        raise ValueError("invalid energy field")
    energy=energy/max(float(energy.max()),1e-12)
    nx,ny,nz=mask.shape
    widths=mask.mean(axis=(1,2))
    min_width=float(widths[1:-1].min())
    roughness=float(np.abs(np.diff(widths)).mean())
    removed=list(map(tuple,np.argwhere(mask&~PROBLEM.pads())))
    added=list(map(tuple,np.argwhere(~mask)))
    def nearby(p):
        values=[]
        for axis in range(3):
            for delta in (-1,1):
                q=list(p);q[axis]+=delta;q=tuple(q)
                if all(0<=v<n for v,n in zip(q,mask.shape)):
                    values.append(float(energy[q]))
        return max(values,default=0.)
    ranked=[]
    for r in removed:
        for a in added:
            distance=sum(abs(int(x)-int(y)) for x,y in zip(r,a))/(nx+ny+nz)
            value=finite_score(swap,(float(energy[r]),nearby(a),float(r[0]/nx),
                                     float(a[0]/nx),distance,min_width,roughness,
                                     float(widths[r[0]]),float(widths[a[0]])))
            if math.isfinite(value):
                ranked.append((value,r,a))
    for _,r,a in sorted(ranked):
        candidate=mask.copy()
        candidate[r],candidate[a]=False,True
        try:
            candidate=validate(PROBLEM,candidate)
        except ValueError:
            continue
        if candidate.sum()!=mask.sum() or np.array_equal(candidate,mask):
            continue
        return candidate,dict(remove=list(map(int,r)),add=list(map(int,a)))
    raise ValueError("no finite feasible material swap")


def episode(candidates,spec,folder,deadline):
    folder.mkdir()
    trace=[]
    rank=callable_formula(spec["rank"],RANK_NAMES)
    swap=callable_formula(spec["swap"],SWAP_NAMES)
    best=None
    current=None
    energy=None
    timed_out=False
    for step in range(BUDGET):
        row=dict(step=step,fem_calls=0,feasible=False)
        try:
            if step==0:
                chosen=select(candidates,rank)
                current=chosen["mask"].copy()
                origin=chosen["kind"]
                row["proposal"]=dict(candidate=origin)
            else:
                current,move=swap_material(current,energy,swap)
                row["proposal"]=move
            row.update(origin=origin,mask_sha256=digest(current))
            with time_limit(deadline):
                row["fem_calls"]=1
                metrics,fields=evaluate(PROBLEM,current)
            row.update(metrics)
            energy=fields["cell_energy"]
            np.savez_compressed(folder/f"step_{step}.npz",**fields)
            if row["feasible"] and (best is None or row["compliance"]<best["compliance"]):
                best=dict(row)
                np.savez_compressed(folder/"best.npz",**fields)
                save(folder/"best.json",best)
        except (TimeoutError,subprocess.TimeoutExpired) as exc:
            timed_out=True
            row["error"]=f"{type(exc).__name__}: {exc}"
        except (ValueError,TypeError,ArithmeticError,RuntimeError,OSError) as exc:
            row["error"]=f"{type(exc).__name__}: {exc}"
        finally:
            trace.append(row)
            save(folder/"trace.json",trace)
        if not row["feasible"]:
            break
    return dict(best=best,fem_calls=sum(r["fem_calls"] for r in trace),
                complete=len(trace)==BUDGET and all(r["feasible"] and r["fem_calls"]==1 for r in trace),
                observations=trace,timed_out=timed_out)


def prompt_for(history,accepted):
    """Show measured outcomes, but do not prime the model with baseline formulas."""
    compact=[]
    for r in history:
        item={k:r.get(k) for k in ("method","score","decision","error","behavior_matches")}
        item["trials"]=[dict(seed=c["seed"],proposals=[dict(
            move=o.get("proposal"),compliance=o.get("compliance"),by_load=o.get("by_load"))
            for o in c["observations"]]) for c in r["cases"]]
        compact.append(item)
    return ("Design a NEW 3D topology material-swap heuristic. The initial candidate selector "
            "is frozen by the controller, and the final FEM budget is two solves. Lower is better. "
            "The old swap only subtracts the neighboring energy from the removed-cell energy. "
            "Your expression MUST combine at least one energy feature with at least one geometry "
            "feature, e.g. distance, axial position or occupied section width. Do not copy the old rule. "
            "Energy variables: remove_energy, add_energy (both normalized to 0..1). "
            "Geometry variables: remove_x, add_x (relative axial location, 0 at clamp), distance "
            "(normalized Manhattan), remove_width, add_width (occupied area fraction at each cell's "
            "axial section), min_width (minimum interior occupied area fraction), roughness "
            "(mean absolute change of section fractions). All geometry features refer to the current "
            "mask before exchange. Use only these exact names and arithmetic + - * / abs min max. "
            "Use safe denominators. No assignments, code blocks or rank formula.\n"
            "Measured results and previous rejections: "+json.dumps(compact,separators=(",",":"))+
            "\nReply with TWO lines, starting with exactly these labels:\n"
            "HYPOTHESIS: one evidence-based sentence\nSWAP: your new arithmetic expression")


def behavior_signature(row):
    """Observed trajectory identity, not proof of equivalence on other problems."""
    if not row["complete"]:
        return None
    return tuple((c["seed"],tuple(o["mask_sha256"] for o in c["observations"]))
                 for c in row["cases"])


def run(studies,out,*,revisions=2,threads=2,seconds=600):
    if not 1<=revisions<=4 or not 1<=threads<=16 or seconds<1:
        raise ValueError("invalid research settings")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    hashes=fingerprints()
    groups,manifest=load_studies(studies,out/"pool")
    deadline=time.monotonic()+seconds
    pool_hash=sha256_file(out/"pool"/"manifest.json")
    save(out/"config.json",dict(protected_sha256=hashes,pool_manifest_sha256=pool_hash,
        seeds=list(groups),fem_budget_per_episode=BUDGET,revisions=revisions,
        shared_generation_soft_fem_calls=sum(e.get("generation_soft_fem_calls",0) for m in manifest for e in m["entries"]),
        shared_prior_final_fem_calls=sum(e.get("prior_final_fem_calls",0) for m in manifest for e in m["entries"]),
        score="mean best final dual-load 3D compliance",model_id=MODEL_ID,model_revision=MODEL_REVISION))
    history=[]
    accepted=None
    seen=set()
    stop="revision_limit"
    for i,method in enumerate(list(BASELINES)+["external"]*revisions):
        if time.monotonic()>=deadline:
            stop="deadline"
            break
        folder=out/f"exp_{i:03d}"
        folder.mkdir()
        row=dict(id=folder.name,method=method,complete=False,decision="discard",
                 score=None,policy=None,cases=[],model=None,error=None)
        try:
            if method=="external":
                if accepted is None:
                    raise ValueError("no feasible reference")
                prompt=prompt_for(history,accepted["policy"])
                (folder/"prompt.txt").write_text(prompt)
                # Independent seeded decoding prevents identical greedy retries.
                with time_limit(deadline):
                    raw,meta=infer(prompt,threads,128,sampling_seed=20261130+i,
                                   system_prompt="Follow the user's two-line labeled format exactly.")
                (folder/"response.txt").write_text(raw)
                row["model"]=meta
                save(folder/"model.json",meta)
                row["frozen_rank"]=accepted["policy"]["rank"]
                hypothesis,spec=parse_swap_response(raw,row["frozen_rank"])
                row["hypothesis"]=hypothesis
                meta["validation"]="passed"
                save(folder/"model.json",meta)
            else:
                spec=policy(BASELINES[method])
                row["hypothesis"]="Fixed reference: "+method
            row["policy"]=spec
            code_hash=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            row["policy_sha256"]=code_hash
            save(folder/"policy.json",spec)
            (folder/"hypothesis.md").write_text(row["hypothesis"]+"\n")
            if code_hash in seen:
                raise ValueError("duplicate policy: normalized formulas already evaluated")
            seen.add(code_hash)
            for seed,candidates in groups.items():
                case=episode(candidates,spec,folder/str(seed),deadline)
                row["cases"].append(dict(seed=seed,**case))
                if case.get("timed_out"):
                    raise TimeoutError("native FEM episode deadline")
            row["complete"]=len(row["cases"])==len(groups) and all(c["complete"] for c in row["cases"])
        except (TimeoutError,subprocess.TimeoutExpired) as exc:
            stop="deadline"
            row["error"]=f"{type(exc).__name__}: {exc}"
        except (ValueError,SyntaxError,TypeError,ArithmeticError,RuntimeError,OSError) as exc:
            row["error"]=f"{type(exc).__name__}: {exc}"
            if row["model"] is not None and "validation" not in row["model"]:
                row["model"].update(validation="rejected",validation_error=str(exc))
                save(folder/"model.json",row["model"])
        if fingerprints()!=hashes or sha256_file(out/"pool"/"manifest.json")!=pool_hash:
            raise ValueError("protected evaluator or frozen manifest changed")
        if row["complete"] and row["error"] is None:
            signature=behavior_signature(row)
            row["behavior_matches"]=[old["id"] for old in history
                                     if behavior_signature(old)==signature]
            row["score"]=float(np.mean([c["best"]["compliance"] for c in row["cases"]]))
            if accepted is None or row["score"]<accepted["score"]-1e-12:
                row["decision"]="keep"
                accepted=row
                save(out/"accepted.json",dict(id=row["id"],policy=spec,score=row["score"]))
        row["fem_calls"]=sum(c["fem_calls"] for c in row["cases"])
        history.append(row)
        save(folder/"metrics.json",row)
        save(out/"history.json",history)
        if stop=="deadline":
            break
    result=dict(winner=accepted["id"] if accepted else None,stop=stop,
                score=accepted["score"] if accepted else None,
                experiments=len(history),fem_calls=sum(r["fem_calls"] for r in history),
                complete_live_revisions=sum(r["method"]=="external" and r["complete"] for r in history),
                novel_observed_live_revisions=sum(r["method"]=="external" and r["complete"]
                    and not r.get("behavior_matches") for r in history))
    save(out/"summary.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,action="append",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--revisions",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seconds",type=int,default=600)
    args=parser.parse_args()
    result=run(args.study,args.out,revisions=args.revisions,threads=args.threads,seconds=args.seconds)
    print(json.dumps(result,indent=2))
    return 0 if result["complete_live_revisions"]>0 and result["stop"]=="revision_limit" else 1


if __name__=="__main__":
    raise SystemExit(main())
