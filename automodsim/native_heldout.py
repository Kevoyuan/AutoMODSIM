"""Freeze audited native research policies; evaluate new seeds without LLM calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from .engine import save
from .native_3d import validate_checkpoint_provenance
from .native_research import (BASELINES, BUDGET, MODEL_ID, MODEL_REVISION,
    fingerprints, policy, parse_swap_response, load_studies, episode)
from .pretrained_oat import sha256_file


def read(path):
    return json.loads(Path(path).read_text())


def digest(spec):
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()


def freeze(run,out):
    run,out=Path(run),Path(out)
    config,history,summary=(read(run/name) for name in ("config.json","history.json","summary.json"))
    manifest=read(run/"pool"/"manifest.json")
    if (summary.get("stop")!="revision_limit"
            or config["protected_sha256"]!=fingerprints()
            or config["pool_manifest_sha256"]!=sha256_file(run/"pool"/"manifest.json")
            or config["seeds"]!=[m["seed"] for m in manifest]
            or config["fem_budget_per_episode"]!=BUDGET
            or len(history)!=summary["experiments"]
            or len(history)!=len(BASELINES)+config["revisions"]):
        raise ValueError("development run is incomplete or evaluator/pool changed")
    if len({r["id"] for r in history})!=len(history):
        raise ValueError("duplicate revision ID")
    entries=[]
    calls=BUDGET*len(config["seeds"])
    baseline_names=set()
    for row in history:
        if not re.fullmatch(r"exp_[0-9]+",row["id"]):
            raise ValueError("invalid experiment ID")
        folder=run/row["id"]
        if read(folder/"metrics.json")!=row:
            raise ValueError("archived metrics changed")
        if not row["complete"]:
            continue
        spec=policy(read(folder/"policy.json"))
        if (row["fem_calls"]!=calls or row["score"] is None
                or not math.isfinite(row["score"]) or row["error"] is not None
                or row["policy"]!=spec or row["policy_sha256"]!=digest(spec)
                or [x["seed"] for x in row["cases"]]!=config["seeds"]
                or not all(x["complete"] and x["fem_calls"]==BUDGET for x in row["cases"])):
            raise ValueError("inconsistent completed revision")
        if not np.isclose(row["score"],np.mean([x["best"]["compliance"] for x in row["cases"]]),rtol=1e-12,atol=0):
            raise ValueError("development score mismatch")
        if row["method"] in BASELINES:
            if row["method"] in baseline_names or spec!=policy(BASELINES[row["method"]]):
                raise ValueError("baseline changed or repeated")
            baseline_names.add(row["method"])
        elif row["method"]=="external":
            meta=read(folder/"model.json")
            raw=(folder/"response.txt").read_text()
            if (meta!=row["model"] or meta["provider"]!="local_transformers"
                    or meta["model_id"]!=MODEL_ID or meta["revision"]!=MODEL_REVISION
                    or meta["validation"]!="passed" or not meta["output_tokens"]>0
                    or meta["response_sha256"]!=hashlib.sha256(raw.encode()).hexdigest()
                    or parse_swap_response(raw,row["frozen_rank"])[1]!=spec):
                raise ValueError("model output provenance mismatch")
        else:
            raise ValueError("unknown completed revision")
        entries.append(dict(id=row["id"],method=row["method"],policy=spec,policy_sha256=digest(spec),
                            development_score=row["score"],development_decision=row["decision"]))
    if baseline_names!=set(BASELINES) or not any(e["method"]=="external" for e in entries):
        raise ValueError("require all references and at least one audited model revision")
    accepted=read(run/"accepted.json")
    winner=next((e for e in entries if e["id"]==summary["winner"]),None)
    if (winner is None or accepted["id"]!=winner["id"] or accepted["policy"]!=winner["policy"]
            or accepted["score"]!=winner["development_score"]
            or summary["score"]!=winner["development_score"]
            or winner["development_decision"]!="keep"
            or winner["development_score"]>min(e["development_score"] for e in entries)+1e-12):
        raise ValueError("development winner mismatch")
    if not manifest or any(m["settings"]!=manifest[0]["settings"] or m["provenance"]!=manifest[0]["provenance"] for m in manifest):
        raise ValueError("development generation settings differ")
    validate_checkpoint_provenance(manifest[0]["provenance"])
    record=dict(schema="automodsim.native-heldout.v1",entries=entries,development_seeds=config["seeds"],
        development_winner=winner["id"],development_history_sha256=sha256_file(run/"history.json"),
        development_pool_sha256=config["pool_manifest_sha256"],protected_sha256=fingerprints(),
        budget=BUDGET,generation_settings=manifest[0]["settings"],provenance=manifest[0]["provenance"])
    out.mkdir(parents=True,exist_ok=False)
    save(out/"frozen.json",record)
    return record


def validate_heldout(record,manifest):
    seeds=[m["seed"] for m in manifest]
    if not seeds or len(set(seeds))!=len(seeds) or set(seeds)&set(record["development_seeds"]):
        raise ValueError("held-out seeds overlap development or are duplicated")
    for m in manifest:
        if m["settings"]!=record["generation_settings"] or m["provenance"]!=record["provenance"]:
            raise ValueError("held-out checkpoint or sampling settings differ")
    return seeds


def summarize(rows,entries,seeds,budget):
    result=[]
    for e in entries:
        group=[r for r in rows if r["id"]==e["id"]]
        valid=[r for r in group if r["complete"] and r["fem_calls"]==budget and r["compliance"] is not None]
        complete=(len(group)==len(seeds)==len(valid)
                  and {r["seed"] for r in valid}==set(seeds))
        result.append(dict(id=e["id"],method=e["method"],development_score=e["development_score"],
            development_winner=e.get("development_winner",False),complete=complete,
            fem_calls=sum(r["fem_calls"] for r in group),completed_episodes=len(valid),
            heldout_score=float(np.mean([r["compliance"] for r in valid])) if complete else None))
    return result


def compare(frozen,studies,out,*,episode_seconds=120):
    frozen,out=Path(frozen),Path(out)
    record=read(frozen)
    frozen_hash=sha256_file(frozen)
    hashes=fingerprints()
    if (record["schema"]!="automodsim.native-heldout.v1"
            or record["protected_sha256"]!=hashes or record["budget"]!=BUDGET
            or episode_seconds<1):
        raise ValueError("invalid frozen evaluator or budget")
    validate_checkpoint_provenance(record["provenance"])
    entries=record["entries"]
    for e in entries:
        if not re.fullmatch(r"exp_[0-9]+",e["id"]) or digest(policy(e["policy"]))!=e["policy_sha256"]:
            raise ValueError("frozen policy mismatch")
        e["development_winner"]=e["id"]==record["development_winner"]
    if len({e["id"] for e in entries})!=len(entries):
        raise ValueError("duplicate frozen policy ID")
    out.mkdir(parents=True,exist_ok=False)
    groups,manifest=load_studies(studies,out/"pool")
    seeds=validate_heldout(record,manifest)
    save(out/"protocol.json",dict(frozen_sha256=frozen_hash,development_winner=record["development_winner"],
        heldout_seeds=seeds,budget=BUDGET,protected_sha256=hashes,editor_invoked=False,
        shared_generation_soft_fem_calls=sum(e.get("generation_soft_fem_calls",0) for m in manifest for e in m["entries"]),
        shared_prior_final_fem_calls=sum(e.get("prior_final_fem_calls",0) for m in manifest for e in m["entries"])))
    rows=[]
    for e in entries:
        folder=out/e["id"]
        folder.mkdir()
        for seed,candidates in groups.items():
            case=episode(candidates,policy(e["policy"]),folder/str(seed),time.monotonic()+episode_seconds)
            best=case["best"]
            rows.append(dict(id=e["id"],method=e["method"],seed=seed,complete=case["complete"],
                fem_calls=case["fem_calls"],compliance=best["compliance"] if best else None,
                by_load=best["by_load"] if best else None,observations=case["observations"]))
            save(out/"episodes.json",rows)
            if fingerprints()!=hashes or sha256_file(frozen)!=frozen_hash:
                raise ValueError("frozen policy or evaluator changed")
    result=summarize(rows,entries,seeds,BUDGET)
    save(out/"summary.json",dict(development_winner=record["development_winner"],rows=result))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    f=subs.add_parser("freeze")
    f.add_argument("--development-run",type=Path,required=True)
    f.add_argument("--out",type=Path,required=True)
    v=subs.add_parser("compare")
    v.add_argument("--frozen",type=Path,required=True)
    v.add_argument("--study",type=Path,action="append",required=True)
    v.add_argument("--out",type=Path,required=True)
    v.add_argument("--episode-seconds",type=int,default=120)
    args=parser.parse_args()
    if args.command=="freeze":
        result=freeze(args.development_run,args.out)
        print(json.dumps(result,indent=2))
        return 0
    result=compare(args.frozen,args.study,args.out,episode_seconds=args.episode_seconds)
    print(json.dumps(result,indent=2))
    return 0 if all(r["complete"] for r in result) else 1


if __name__=="__main__":
    raise SystemExit(main())
