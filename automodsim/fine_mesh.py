"""Independent mesh-sensitivity audit of frozen archived binary geometries."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import numpy as np
from .engine import save
from .fem import evaluate
from .native_3d import PROBLEM
from .native_heldout import freeze
from .pretrained_oat import sha256_file
from .problems import validate

LEVELS=(1,2,3)

def read(path):
    return json.loads(Path(path).read_text())

def load_mask(path,expected):
    with np.load(path,allow_pickle=False) as data:
        mask=validate(PROBLEM,data["mask"])
    if mask.sum()!=int(PROBLEM.domain().sum()*PROBLEM.fraction):
        raise ValueError("archived mask has wrong material budget")
    if not expected["feasible"] or not np.isfinite(expected["compliance"]):
        raise ValueError("archived source must be feasible")
    return mask

def digest(mask):
    return hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()

def candidates(development,heldout,simp,frozen):
    """Include every complete policy on both recorded seeds; no post-hoc filtering."""
    rows=[]
    def add(group,name,path,expected):
        path=Path(path)
        mask=load_mask(path,expected)
        rows.append(dict(group=group,name=name,path=str(path),source_sha256=sha256_file(path),
            mask_sha256=digest(mask),coarse_expected=float(expected["compliance"]),mask=mask))
    for group,root,seed,policy_root in (
        ("development",development,11,development/"native-research"),
        ("heldout",heldout,47,heldout/"heldout")):
        generation=root/("native-guidance" if group=="development" else "heldout-guidance")
        summary=read(generation/"summary.json")
        for method in ("unguided","guided"):
            add(group,"raw_"+method,generation/method/"physics"/"fem_3d.npz",summary[method]["metrics"])
        for entry in frozen["entries"]:
            folder=policy_root/entry["id"]/str(seed)
            add(group,entry["id"]+"_"+entry["method"],folder/"best.npz",read(folder/"best.json"))
    sc=read(simp/"summary.json")
    if read(simp/"config.json")["problem"]!=json.loads(json.dumps(asdict(PROBLEM))):
        raise ValueError("SIMP problem differs")
    for row in sc["rows"]:
        method=row["method"]
        name=method if method=="simp" else f"{method}_{row['seed']}"
        add("conventional",name,simp/name/"best.npz",row["best"])
    return rows

def refine(mask,level):
    if type(level) is not int or not 1<=level<=3:
        raise ValueError("unsupported refinement level")
    p=replace(PROBLEM,shape=tuple(n*level for n in PROBLEM.shape),spacing=PROBLEM.spacing/level)
    result=mask
    for axis in range(3):
        result=np.repeat(result,level,axis=axis)
    return p,result

def audit_mask(mask,out):
    out.mkdir()
    rows=[]
    for level in LEVELS:
        problem,geometry=refine(mask,level)
        metrics,fields=evaluate(problem,geometry)
        if not metrics["feasible"]:
            raise ArithmeticError("refined geometry infeasible")
        row=dict(level=level,spacing=problem.spacing,tetrahedra=len(fields["cells"]),
            compliance=metrics["compliance"],by_load=metrics["by_load"],volume=metrics["volume_mm3"],
            max_displacement_mm=metrics["max_displacement_mm"],stress_p95_mpa=metrics["stress_p95_mpa"],
            fem_calls=1)
        if rows and (abs(row["volume"]-rows[0]["volume"])>1e-7 or
                row["tetrahedra"]!=rows[0]["tetrahedra"]*level**3):
            raise ArithmeticError("geometry or volume changed")
        np.savez_compressed(out/f"level_{level}.npz",**fields)
        rows.append(row);save(out/"summary.json",rows)
    return rows

def run(development,heldout,simp,out):
    development,heldout,simp,out=map(Path,(development,heldout,simp,out))
    out.mkdir(parents=True,exist_ok=False)
    frozen=freeze(development/"native-research",out/"frozen")
    archived=read(heldout/"frozen"/"frozen.json")
    if frozen!=archived:
        raise ValueError("held-out archive does not match audited development policies")
    selections=candidates(development,heldout,simp,frozen)
    save(out/"config.json",dict(problem=asdict(PROBLEM),levels=LEVELS,
        candidates=[{k:v for k,v in x.items() if k!="mask"} for x in selections],
        scope="fixed coarse winners only, no reoptimization, duplicate geometries cached"))
    rows=[];cache={}
    for candidate in selections:
        key=candidate["mask_sha256"]
        if key not in cache:
            cache[key]=audit_mask(candidate["mask"],out/key)
        levels=cache[key]
        if not np.isclose(levels[0]["compliance"],candidate["coarse_expected"],rtol=1e-8,atol=1e-12):
            raise ValueError("coarse archival score did not reproduce: "+candidate["name"])
        rows.append(dict(**{k:v for k,v in candidate.items() if k!="mask"},
            levels=levels,coarse_to_fine_change=(levels[-1]["compliance"]/levels[0]["compliance"]-1),
            last_refinement_change=(levels[-1]["compliance"]/levels[-2]["compliance"]-1)))
        save(out/"summary.json",dict(rows=rows,unique_geometries=len(cache),
             refinement_fem_calls=len(cache)*len(LEVELS)))
    return read(out/"summary.json")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("development","heldout","simp","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    result=run(a.development,a.heldout,a.simp,a.out)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
