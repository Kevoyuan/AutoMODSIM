"""Live, bounded Python source discovery using actual FEM feedback."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from scipy.ndimage import convolve
from .engine import PACKAGE, episode, fingerprints, save, time_limit
from .local_editor import infer
from .native_3d import PROBLEM, connected_projection_3d
from .problems import Problem

ARGS=("x","y","z","energy","nearby","occupied","step","jitter")
CALLS={"abs","min","max"}
BASELINE="""def rank(x, y, z, energy, nearby, occupied, step, jitter):
    if step == 0:
        return abs(y) + abs(z) - 0.2 * x + 0.1 * jitter
    return nearby + 0.2 * occupied + 0.1 * jitter
"""
BUDGET=3
SEEDS=(11,29)

def validate_source(source):
    if not isinstance(source,str) or len(source)>4000:
        raise ValueError("invalid or oversized source")
    tree=ast.parse(source)
    if len(list(ast.walk(tree)))>240 or len(tree.body)!=1:
        raise ValueError("expected one bounded rank function")
    f=tree.body[0]
    if (not isinstance(f,ast.FunctionDef) or f.name!="rank" or f.decorator_list
        or f.returns is not None or f.args.posonlyargs or f.args.kwonlyargs
        or f.args.vararg or f.args.kwarg or f.args.defaults or f.args.kw_defaults
        or tuple(a.arg for a in f.args.args)!=ARGS or any(a.annotation for a in f.args.args)):
        raise ValueError("invalid rank signature")
    allowed=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.If,
        ast.Assign,ast.Name,ast.Load,ast.Store,ast.Constant,ast.BinOp,ast.UnaryOp,
        ast.Add,ast.Sub,ast.Mult,ast.Div,ast.USub,ast.UAdd,ast.Compare,ast.Lt,
        ast.LtE,ast.Gt,ast.GtE,ast.Eq,ast.NotEq,ast.BoolOp,ast.And,ast.Or,
        ast.Not,ast.IfExp,ast.Call)
    locals_=set()
    for node in ast.walk(f):
        if isinstance(node,ast.Assign):
            if len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
                raise ValueError("assignments must target one local name")
            name=node.targets[0].id
            if name in set(ARGS)|CALLS|{"rank"} or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}",name):
                raise ValueError("invalid local variable")
            locals_.add(name)
    for node in ast.walk(tree):
        if not isinstance(node,allowed):
            raise ValueError("unsupported Python syntax: "+type(node).__name__)
        if isinstance(node,ast.Name) and node.id not in set(ARGS)|locals_|CALLS:
            raise ValueError("unknown variable: "+node.id)
        if isinstance(node,ast.Call):
            if (not isinstance(node.func,ast.Name) or node.func.id not in CALLS
                or node.keywords or not 1<=len(node.args)<=6
                or (node.func.id=="abs" and len(node.args)!=1)):
                raise ValueError("only bounded abs/min/max calls are allowed")
        if isinstance(node,ast.Constant):
            if type(node.value) not in (int,float) or not math.isfinite(node.value) or abs(node.value)>10000:
                raise ValueError("invalid numeric constant")
    if not any(isinstance(n,ast.Return) for n in ast.walk(f)):
        raise ValueError("rank must return a numeric score")
    if not any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id in ARGS[:6] for n in ast.walk(f)):
        raise ValueError("rank must use a spatial or physical feature")
    return ast.unparse(tree).strip()+"\n"

def parse_response(raw):
    fenced=re.findall(r"(?s)\x60\x60\x60(?:python)?\s*(.*?)\x60\x60\x60",raw)
    if len(fenced)>1:
        raise ValueError("expected one code block")
    if fenced:
        source=fenced[0].strip()
    else:
        start=raw.find("def rank(")
        if start<0:
            raise ValueError("missing generated rank function")
        source=raw[start:].strip()
    return validate_source(source)

def executable(source):
    return validate_source(source)+"\nfrom automodsim.source_discovery import propose_with_rank\n\ndef propose_design(request):\n    return propose_with_rank(request, rank)\n"

def propose_with_rank(request,rank):
    p=Problem(**{**request["problem"],"shape":tuple(request["problem"]["shape"])})
    if p.name not in ("cantilever_3d","multi_load") or len(p.shape)!=3 or not p.domain().all():
        raise ValueError("source policy supports rectangular 3D cases only")
    if request["target"]!=int(p.domain().sum()*p.fraction):
        raise ValueError("target mismatch")
    best=request["best"]
    energy=np.asarray(best["energy"],dtype=float) if best else np.zeros(p.shape)
    occupied=np.asarray(best["mask"],dtype=bool) if best else np.zeros(p.shape,dtype=bool)
    energy=energy/max(float(energy.max()),1e-12)
    kernel=np.zeros((3,3,3))
    kernel[0,1,1]=kernel[2,1,1]=kernel[1,0,1]=kernel[1,2,1]=kernel[1,1,0]=kernel[1,1,2]=1
    nearby=convolve(energy,kernel,mode="constant")/6
    rng=np.random.default_rng([request["seed"],request["step"]])
    jitter=rng.random(p.shape)
    priority=np.zeros(p.shape)
    for index in np.ndindex(p.shape):
        x=(index[0]+.5)/p.shape[0]
        y=2*(index[1]+.5)/p.shape[1]-1
        z=2*(index[2]+.5)/p.shape[2]-1
        score=rank(x,y,z,float(energy[index]),float(nearby[index]),float(occupied[index]),
                   float(request["step"]),float(jitter[index]))
        if type(score) not in (float,int) or not math.isfinite(score):
            raise ValueError("rank returned nonfinite or nonnumeric value")
        priority[index]=score
    mask=connected_projection_3d(p,priority)
    return dict(mask=mask.astype(int).tolist(),params=[])

def prompt_for(history,accepted):
    compact=[{k:r.get(k) for k in ("id","score","decision","error","cases")} for r in history]
    return ("Write a NEW Python algorithm for 3D structural design cell priority. "
        "Higher rank means more preferred material. Fixed controller projects to a connected "
        "65% volume solid then evaluates two independent Y/Z loads with actual FEM. "
        "You have three FEM evaluations per seed. The source can use several statements, "
        "local assignments and if/else branches to change the algorithm across steps. "
        "Exact signature: def rank(x, y, z, energy, nearby, occupied, step, jitter): "
        "x is 0 at clamp, near 1 at free end; y,z in [-1,1]; energy and nearby are normalized "
        "previous-best cell and adjacent energies; occupied=0 or 1; step=0,1,2; "
        "jitter in [0,1]. Energy is zero at step 0. "
        "Only numeric constants, arithmetic + - * /, comparisons, if/else, local assignments, "
        "return, abs/min/max. No imports, loops, attributes, annotations, arrays or other calls. "
        "Return a finite scalar in every branch. Do not copy the accepted function. "
        "Output exactly one Python code block containing the full rank function, no prose.\n"
        "Accepted source:\n"+accepted+"\nActual observations:\n"+json.dumps(compact,separators=(",",":")))

def protected():
    result=fingerprints()
    for name in ("source_discovery.py","local_editor.py","native_3d.py","pretrained_oat.py"):
        result[name]=hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest()
    return result

def run(out,*,revisions=3,threads=2,seconds=1200):
    if not 1<=revisions<=4 or not 1<=threads<=16 or seconds<1:
        raise ValueError("invalid research resources")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    hashes=protected()
    deadline=time.monotonic()+seconds
    save(out/"config.json",dict(protected_sha256=hashes,seeds=SEEDS,budget=BUDGET,
                              problem=PROBLEM.__dict__,revisions=revisions))
    history=[];accepted=None;seen=set()
    stop="revision_limit"
    for i in range(revisions+1):
        folder=out/f"exp_{i:03d}";folder.mkdir()
        row=dict(id=folder.name,method="reference" if i==0 else "live_source",
                 decision="discard",score=None,fem_calls=0,cases=[],error=None,model=None)
        timed_out=False
        try:
            if i==0:
                source=validate_source(BASELINE)
            else:
                if accepted is None:
                    raise ValueError("no feasible reference")
                prompt=prompt_for(history,accepted["source"])
                (folder/"prompt.txt").write_text(prompt)
                with time_limit(deadline):
                    raw,meta=infer(prompt,threads,384,sampling_seed=20261201+i,
                        system_prompt="Return only the requested valid Python function.")
                (folder/"response.txt").write_text(raw)
                row["model"]=meta
                save(folder/"model.json",meta)
                source=parse_response(raw)
            row["source"]=source
            code_hash=hashlib.sha256(source.encode()).hexdigest()
            row["source_sha256"]=code_hash
            (folder/"design.py").write_text(executable(source))
            (folder/"rank.py").write_text(source)
            if code_hash in seen:
                raise ValueError("duplicate normalized Python source")
            seen.add(code_hash)
            for seed in SEEDS:
                case_folder=folder/str(seed)
                try:
                    best,trace=episode(PROBLEM,seed,BUDGET,executable(source),case_folder,deadline,
                                        fem_limit=BUDGET)
                except (TimeoutError,subprocess.TimeoutExpired):
                    # The engine writes its trace in finally, including charged
                    # solver attempts. Preserve partial observations but never
                    # promote a timed-out revision to an accepted score.
                    trace_path=case_folder/"trace.json"
                    trace=json.loads(trace_path.read_text()) if trace_path.is_file() else []
                    best_path=case_folder/"best.json"
                    best={"score":json.loads(best_path.read_text())["compliance"]} if best_path.is_file() else None
                    row["cases"].append(dict(seed=seed,calls=sum(t["fem_calls"] for t in trace),
                        score=best["score"] if best else None,complete=False,
                        compliance_trace=[r.get("compliance") if r["feasible"] else None for r in trace]))
                    raise
                calls=sum(t["fem_calls"] for t in trace)
                row["cases"].append(dict(seed=seed,calls=calls,score=best["score"] if best else None,
                    compliance_trace=[r.get("compliance") if r["feasible"] else None for r in trace]))
            if not all(c["calls"]==BUDGET and c["score"] is not None for c in row["cases"]):
                raise ValueError("incomplete matched FEM budget")
            row["score"]=float(np.mean([c["score"] for c in row["cases"]]))
            if accepted is None or row["score"]<accepted["score"]-1e-12:
                row["decision"]="keep";accepted=row
                (out/"accepted.py").write_text(executable(source))
        except (TimeoutError,subprocess.TimeoutExpired) as exc:
            timed_out=True
            row["error"]=f"{type(exc).__name__}: {exc}"
        except (ValueError,SyntaxError,ArithmeticError,RuntimeError,OSError) as exc:
            row["error"]=f"{type(exc).__name__}: {exc}"
        finally:
            row["fem_calls"]=sum(r["fem_calls"] for f in folder.glob("*/trace.json") for r in json.loads(f.read_text()))
            history.append(row)
            save(folder/"metrics.json",row);save(out/"history.json",history)
        if protected()!=hashes:
            raise ValueError("protected code changed")
        if timed_out:
            stop="deadline"
            break
        if i==0 and accepted is None:
            stop="no_feasible_reference"
            break
    result=dict(winner=accepted["id"] if accepted else None,stop=stop,
        score=accepted["score"] if accepted else None,
        fem_calls=sum(r["fem_calls"] for r in history),
        completed_live=sum(r["method"]=="live_source" and r["score"] is not None for r in history))
    save(out/"summary.json",result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--revisions",type=int,default=3)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seconds",type=int,default=1200)
    args=p.parse_args()
    result=run(args.out,revisions=args.revisions,threads=args.threads,seconds=args.seconds)
    print(json.dumps(result,indent=2))
    return 0 if result["completed_live"]>0 and result["stop"]=="revision_limit" else 1

if __name__=="__main__":
    raise SystemExit(main())
