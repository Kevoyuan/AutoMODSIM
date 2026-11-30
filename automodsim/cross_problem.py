"""Frozen source-policy transfer to new physical problems without an editor."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
import subprocess
from pathlib import Path
import time
import numpy as np
from .engine import episode,save
from .fem import evaluate
from .native_3d import PROBLEM
from .pretrained_oat import sha256_file
from .source_discovery import (BASELINE,BUDGET,SEEDS,executable,parse_response,
                               protected,validate_source)
from .local_editor import MODEL_ID,MODEL_REVISION
from .simp import SIMP,binary,reference

CASES={
    "long_single_y":replace(PROBLEM,name="cantilever_3d",shape=(14,5,4),fraction=.60,force=15.),
    "wide_dual_yz":replace(PROBLEM,shape=(9,6,6),fraction=.70,force=8.),
}
TEST_SEEDS=(47,83)

def read(path):
    return json.loads(Path(path).read_text())

def freeze(source,out):
    source,out=Path(source),Path(out)
    config,history,summary=(read(source/n) for n in ("config.json","history.json","summary.json"))
    if summary.get("stop")!="revision_limit":
        raise ValueError("incomplete source research run; cannot freeze")
    if (config["protected_sha256"]!=protected() or config["seeds"]!=list(SEEDS)
            or config["budget"]!=BUDGET or config["problem"]!=json.loads(json.dumps(asdict(PROBLEM)))
            or len(history)!=config["revisions"]+1
            or sum(r["fem_calls"] for r in history)!=summary["fem_calls"]):
        raise ValueError("source research archive or evaluator mismatch")
    entries=[]
    for index,row in enumerate(history):
        if row["id"]!=f"exp_{index:03d}":
            raise ValueError("unexpected revision ID")
        folder=source/row["id"]
        if read(folder/"metrics.json")!=row:
            raise ValueError("source research row mismatch")
        if row["score"] is None:
            continue
        code=validate_source((folder/"rank.py").read_text())
        if (row["source"]!=code or row["source_sha256"]!=hashlib.sha256(code.encode()).hexdigest()
                or (folder/"design.py").read_text()!=executable(code)
                or row["fem_calls"]!=len(SEEDS)*BUDGET
                or [x["seed"] for x in row["cases"]]!=list(SEEDS)
                or not all(x["calls"]==BUDGET and x["score"] is not None for x in row["cases"])
                or not np.isclose(row["score"],np.mean([x["score"] for x in row["cases"]]),rtol=1e-12)):
            raise ValueError("inconsistent completed source policy")
        if index==0:
            if row["method"]!="reference" or code!=validate_source(BASELINE):
                raise ValueError("source reference changed")
        else:
            meta=read(folder/"model.json")
            raw=(folder/"response.txt").read_text()
            if (row["method"]!="live_source" or meta!=row["model"]
                    or meta["model_id"]!=MODEL_ID or meta["revision"]!=MODEL_REVISION
                    or meta["provider"]!="local_transformers" or meta["output_tokens"]<=0
                    or hashlib.sha256(raw.encode()).hexdigest()!=meta["response_sha256"]
                    or parse_response(raw)!=code):
                raise ValueError("invalid live source provenance")
        entries.append(dict(id=row["id"],method=row["method"],source=code,
                     source_sha256=row["source_sha256"],development_score=row["score"]))
    winner=next((x for x in entries if x["id"]==summary["winner"]),None)
    if (winner is None or winner["development_score"]!=summary["score"]
            or (source/"accepted.py").read_text()!=executable(winner["source"])
            or winner["development_score"]>min(e["development_score"] for e in entries)+1e-12
            or not any(e["method"]=="live_source" for e in entries)):
        raise ValueError("missing audited live strategy or inconsistent winner")
    result=dict(entries=entries,development_seeds=list(SEEDS),development_winner=winner["id"],
        history_sha256=sha256_file(source/"history.json"),protected_sha256=protected(),
        budget=BUDGET)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"frozen.json",result)
    return result

def normalized(compliance,solid):
    if not np.isfinite(compliance) or not np.isfinite(solid) or solid<=0:
        raise ValueError("invalid compliance or solid reference")
    return float(compliance/solid)

def source_case(problem,seed,entry,out):
    source=executable(entry["source"])
    error=None
    try:
        best,trace=episode(problem,seed,BUDGET,source,out,time.monotonic()+120,fem_limit=BUDGET)
    except (TimeoutError,subprocess.TimeoutExpired) as exc:
        error=f"{type(exc).__name__}: {exc}"
        trace=read(out/"trace.json") if (out/"trace.json").is_file() else []
        best={"score":read(out/"best.json")["compliance"]} if (out/"best.json").is_file() else None
    calls=sum(x["fem_calls"] for x in trace)
    return dict(method=entry["id"],seed=seed,soft_fem_calls=0,binary_fem_calls=calls,
        compliance=best["score"] if best else None,
        complete=error is None and calls==BUDGET and best is not None,error=error)

def simp_case(problem,out):
    """Two soft solves and one final binary solve, matching three total solves."""
    out.mkdir()
    solver=SIMP(problem)
    x=solver.initial();trace=[]
    for i in range(BUDGET-1):
        value,dc,rho,loads=solver.solve(x)
        trace.append(dict(step=i,soft_compliance=value,soft_fraction=float(rho.mean()),soft_fem_calls=1))
        x=solver.update(x,dc)
    # No extra soft evaluation: physical() only applies the density filter.
    m,f=binary(problem,solver.physical(x).reshape(problem.shape),out/"final")
    np.savez_compressed(out/"best.npz",**f)
    save(out/"trace.json",trace)
    return dict(method="simp",seed=None,soft_fem_calls=BUDGET-1,binary_fem_calls=1,
        compliance=m["compliance"],complete=True)

def summarize(rows,methods,case_ids,seeds):
    result=[]
    for method in methods:
        group=[r for r in rows if r["method"]==method]
        expected={(case,seed) for case in case_ids for seed in ((None,) if method=="simp" else seeds)}
        complete=(len(group)==len(expected) and {(r["case"],r["seed"]) for r in group}==expected
            and all(r["complete"] and r["normalized_compliance"] is not None for r in group))
        result.append(dict(method=method,complete=complete,
            fem_calls=sum(r["soft_fem_calls"]+r["binary_fem_calls"] for r in group),
            episodes=len(group),
            score=float(np.mean([r["normalized_compliance"] for r in group])) if complete else None))
    return result

def run(source,out,seeds=TEST_SEEDS):
    if not seeds or len(set(seeds))!=len(seeds) or set(seeds)&set(SEEDS) or min(seeds)<0:
        raise ValueError("invalid held-out seeds")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    record=freeze(source,out/"frozen")
    frozen_hash=sha256_file(out/"frozen"/"frozen.json")
    save(out/"config.json",dict(cases={k:asdict(p) for k,p in CASES.items()},seeds=seeds,
        frozen_sha256=frozen_hash,total_fem_budget=BUDGET,
        normalization="same-case independent full-solid compliance; one separate solve per case",
        editor_invoked=False,scope="numerical source policy transfer; no neural generation"))
    rows=[]
    def add(case,solid,row):
        row.update(case=case,solid_compliance=solid,
            normalized_compliance=normalized(row["compliance"],solid) if row["compliance"] is not None else None)
        rows.append(row);save(out/"episodes.json",rows)
        if protected()!=record["protected_sha256"] or sha256_file(out/"frozen"/"frozen.json")!=frozen_hash:
            raise ValueError("protected code or frozen source changed")
    for case,problem in CASES.items():
        folder=out/case;folder.mkdir()
        solid,_=evaluate(problem,problem.domain())
        save(folder/"solid.json",solid)
        add(case,solid["compliance"],simp_case(problem,folder/"simp"))
        for seed in seeds:
            for method in ("random","energy"):
                r=reference(problem,folder/f"{method}_{seed}",BUDGET,seed,method)
                add(case,solid["compliance"],dict(method=method,seed=seed,soft_fem_calls=0,
                    binary_fem_calls=r["binary_fem_calls"],compliance=r["best"]["compliance"],complete=True))
            for e in record["entries"]:
                add(case,solid["compliance"],source_case(problem,seed,e,folder/f"{e['id']}_{seed}"))
    summary=summarize(rows,["simp","random","energy"]+[e["id"] for e in record["entries"]],list(CASES),seeds)
    result=dict(rows=summary,development_winner=record["development_winner"],reference_fem_calls=len(CASES),
        comparison_fem_calls=sum(r["fem_calls"] for r in summary))
    save(out/"summary.json",result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=run(a.source,a.out)
    print(json.dumps(result,indent=2))
    return 0 if all(r["complete"] for r in result["rows"]) else 1

if __name__=="__main__":
    raise SystemExit(main())
