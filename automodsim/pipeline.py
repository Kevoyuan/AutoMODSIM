"""Versioned orchestration over the existing, independently verified research engines.

No model or evaluator is replaced here. A profile describes one coherent research
protocol; not every generator supports every combination of domain, agent and
budget. The stage manifest distinguishes actual new work from archived evidence.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from .engine import save
from .problems import SEEDS

SCHEMA="automodsim.research.v1"
COMMON={"schema","profile","report_html"}
NUMERICAL=dict(iterations=5,budget=5,fem_budget=100,seconds=240,
    experiment_seconds=90,patience=5,agent="heuristic",agent_command=None,
    agent_env=[],initial_design=None,heldout_budget=5,heldout_proposal_cap=25,
    heldout_seeds=[47,83],episode_seconds=120)
NATIVE=dict(mode="live",development_seeds=[11],heldout_seeds=[47],
    development_studies=[],heldout_studies=[],development_run=None,upstream=None,
    revisions=4,threads=2,seconds=1200,steps=8,scale=2,strength=.015,
    guide_calls=2,physicsnemo_check=False,episode_seconds=120)


def positive(value,name,maximum=None):
    if type(value) is not int or value<1 or (maximum is not None and value>maximum):
        raise ValueError(f"{name} must be a positive integer in the supported range")


def seeds(value,name):
    if (not isinstance(value,list) or not value or any(type(s) is not int or s<0 for s in value)
            or len(set(value))!=len(value)):
        raise ValueError(f"{name} must contain distinct nonnegative integer seeds")
    return value


def file_path(value,base,name,*,directory=False):
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f"{name} must be a path string")
    p=(base/value).resolve()
    if not (p.is_dir() if directory else p.is_file()):
        raise ValueError(f"{name} does not exist: {p}")
    return str(p)


def study_paths(value,base,name,expected):
    if not isinstance(value,list):
        raise ValueError(f"{name} must be a list of study directories")
    paths=[file_path(p,base,name,directory=True) for p in value]
    if paths:
        actual=[json.loads((Path(p)/"config.json").read_text())["seed"] for p in paths]
        if actual!=expected:
            raise ValueError(f"{name} seeds must match the configured order exactly")
    return paths


def reject_duplicate_keys(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("duplicate config key: "+key)
        result[key]=value
    return result


def load_config(path):
    path=Path(path).resolve()
    raw=path.read_bytes()
    user=json.loads(raw,object_pairs_hook=reject_duplicate_keys)
    if not isinstance(user,dict) or user.get("schema")!=SCHEMA:
        raise ValueError("unsupported or missing research schema")
    profile=user.get("profile")
    if profile not in ("numerical","native-3d"):
        raise ValueError("profile must be numerical or native-3d")
    defaults=NUMERICAL if profile=="numerical" else NATIVE
    unknown=set(user)-COMMON-set(defaults)
    if unknown:
        raise ValueError("unknown configuration fields: "+", ".join(sorted(unknown)))
    cfg={**defaults,"report_html":False,**user}
    if type(cfg["report_html"]) is not bool:
        raise ValueError("report_html must be boolean")
    if profile=="numerical":
        for name in ("iterations","budget","fem_budget","seconds","experiment_seconds","patience",
                     "heldout_budget","heldout_proposal_cap","episode_seconds"):
            positive(cfg[name],name)
        if cfg["heldout_proposal_cap"]<cfg["heldout_budget"]:
            raise ValueError("held-out proposal cap must be >= FEM budget")
        seeds(cfg["heldout_seeds"],"heldout_seeds")
        if set(cfg["heldout_seeds"]) & set(SEEDS):
            raise ValueError("held-out seeds overlap development")
        if cfg["agent"] not in ("heuristic","coding"):
            raise ValueError("numerical agent must be heuristic or coding")
        cmd=cfg["agent_command"]
        if (cfg["agent"]=="coding" and (not isinstance(cmd,list) or not cmd
                or any(not isinstance(x,str) or not x for x in cmd))) or (cfg["agent"]=="heuristic" and cmd is not None):
            raise ValueError("only coding mode accepts a nonempty agent_command argv")
        env=cfg["agent_env"]
        if (not isinstance(env,list) or any(not isinstance(x,str) or not x.isidentifier() for x in env)
                or (env and cfg["agent"]!="coding")):
            raise ValueError("agent_env must be variable names for the coding editor only")
        if cfg["initial_design"] is not None:
            cfg["initial_design"]=file_path(cfg["initial_design"],path.parent,"initial_design")
    else:
        if cfg["mode"] not in ("live","replay"):
            raise ValueError("native mode must be live or replay")
        for name in ("development_seeds","heldout_seeds"):
            seeds(cfg[name],name)
        if set(cfg["development_seeds"]) & set(cfg["heldout_seeds"]):
            raise ValueError("held-out seeds overlap development")
        for name,maximum in (("revisions",4),("threads",16),("seconds",None),("steps",64),
                            ("scale",4),("guide_calls",None),("episode_seconds",None)):
            positive(cfg[name],name,maximum)
        if cfg["steps"]<2 or cfg["guide_calls"]>2*cfg["steps"]-1:
            raise ValueError("invalid native denoising/guide-call budget")
        if type(cfg["strength"]) not in (int,float) or not 0<cfg["strength"]<=.1:
            raise ValueError("strength must be in (0,0.1]")
        if type(cfg["physicsnemo_check"]) is not bool:
            raise ValueError("physicsnemo_check must be boolean")
        for group in ("development","heldout"):
            cfg[group+"_studies"]=study_paths(cfg[group+"_studies"],path.parent,
                group+"_studies",cfg[group+"_seeds"])
        if cfg["mode"]=="replay":
            cfg["development_run"]=file_path(cfg["development_run"],path.parent,"development_run",directory=True)
            if cfg["development_studies"]:
                raise ValueError("replay uses archived development_run, not development_studies")
            source=json.loads((Path(cfg["development_run"])/"config.json").read_text())
            if source["seeds"]!=cfg["development_seeds"]:
                raise ValueError("archived development run seeds differ from configuration")
        elif cfg["development_run"] is not None:
            raise ValueError("live mode cannot silently reuse a development run")
        if cfg["upstream"] is not None:
            cfg["upstream"]=file_path(cfg["upstream"],path.parent,"upstream",directory=True)
        if (not cfg["heldout_studies"] or (cfg["mode"]=="live" and not cfg["development_studies"])) and not cfg["upstream"]:
            raise ValueError("fresh native studies require an upstream checkout")
    return cfg,hashlib.sha256(raw).hexdigest()


@dataclass
class Session:
    out: Path
    record: dict

    def write(self):
        save(self.out/"pipeline.json",self.record)

    def stage(self,name,fn,*,source="new"):
        row=dict(name=name,status="running",source=source)
        self.record["stages"].append(row)
        self.write()
        start=time.monotonic()
        try:
            result=fn()
        except BaseException as exc:
            row.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            row["status"]="complete"
            return result
        finally:
            row["seconds"]=time.monotonic()-start
            self.write()


def html_report(roots,out):
    from .dashboard import payload,render
    return str(render(payload(roots),out))


def numerical(cfg,s):
    from .engine import run
    from .comparison import compare
    development=s.out/"development"
    def develop():
        result=run(development,cfg["iterations"],cfg["budget"],cfg["fem_budget"],
            cfg["seconds"],cfg["patience"],cfg["agent_command"],
            Path(cfg["initial_design"]) if cfg["initial_design"] else None,
            cfg["experiment_seconds"],agent_env=cfg["agent_env"])
        s.record["development"]=result
        s.write()
        if result["status"] != "complete" or not result["winner"]:
            raise ValueError("development research incomplete: " + result["stop"])
        return result
    s.stage("development",develop)
    def heldout():
        rows=compare(s.out/"heldout",suite="heldout",mode="fem",budget=cfg["heldout_budget"],
            proposal_cap=cfg["heldout_proposal_cap"],seeds=cfg["heldout_seeds"],
            seconds=cfg["episode_seconds"],research_run=development)
        s.record["heldout"]=rows
        s.write()
        if any(r["score"] is None for r in rows):
            raise ValueError("one or more held-out strategies did not complete the matched FEM budget")
        return rows
    s.stage("heldout",heldout)
    if cfg["report_html"]:
        s.record["report"]=s.stage("report",lambda:html_report([development,s.out/"heldout"],s.out/"report.html"))
    s.record["protocol"]="development equal proposals; held-out equal charged FEM calls"
    s.record["agent_kind"]=cfg["agent"]


def native_studies(cfg,s,group):
    existing=cfg[group+"_studies"]
    if existing:
        s.stage(group+"_study_selection",lambda:existing,source="archived")
        return [Path(p) for p in existing]
    from .native_guidance import run
    parent=s.out/(group+"_generation")
    parent.mkdir()
    paths=[]
    for seed in cfg[group+"_seeds"]:
        dest=parent/str(seed)
        s.stage(group+"_generation_"+str(seed),lambda:run(dest,Path(cfg["upstream"]),seed=seed,
            steps=cfg["steps"],scale=cfg["scale"],strength=cfg["strength"],guide_calls=cfg["guide_calls"],
            threads=cfg["threads"],physicsnemo_check=cfg["physicsnemo_check"]))
        paths.append(dest)
    return paths


def native(cfg,s):
    from .native_heldout import freeze,compare
    from .native_research import run
    # The editor is never given held-out study paths or outputs by this controller.
    if cfg["mode"]=="replay":
        development=Path(cfg["development_run"])
        dev_studies=[]
        result=s.stage("development_archive",lambda:json.loads((development/"summary.json").read_text()),
                       source="archived")
    else:
        dev_studies=native_studies(cfg,s,"development")
        development=s.out/"development"
        def research():
            result=run(dev_studies,development,revisions=cfg["revisions"],
                threads=cfg["threads"],seconds=cfg["seconds"])
            s.record["development"]=result
            s.write()
            if result["stop"]!="revision_limit" or not result["complete_live_revisions"]:
                raise ValueError("incomplete native research or no completed live model revision")
            return result
        result=s.stage("development",research)
    s.record["development"]=result
    s.write()
    frozen=s.stage("freeze",lambda:freeze(development,s.out/"frozen"))
    s.record["frozen_policy_count"]=len(frozen["entries"])
    s.write()
    test_studies=native_studies(cfg,s,"heldout")
    def evaluate():
        rows=compare(s.out/"frozen"/"frozen.json",test_studies,s.out/"heldout",
            episode_seconds=cfg["episode_seconds"])
        s.record["heldout"]=rows
        s.write()
        if not rows or not all(r["complete"] for r in rows):
            raise ValueError("one or more frozen policies did not complete the matched FEM budget")
        return rows
    s.stage("heldout",evaluate)
    if cfg["report_html"]:
        roots=[development,*dev_studies,*test_studies,s.out/"heldout"]
        s.record["report"]=s.stage("report",lambda:html_report(roots,s.out/"report.html"))
    s.record["protocol"]="same fixed multi_load domain; matched two-FEM refinement per seed; held-out seeds only"
    s.record["agent_kind"]="qwen restricted formulas"
    s.record["editor_invoked"]=cfg["mode"]=="live"


def run_config(path,out):
    cfg,digest=load_config(path)
    if cfg["report_html"]:
        try:
            import plotly
        except ImportError as exc:
            raise ValueError("report_html requires pip install -e '.[dashboard]'") from exc
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"resolved_config.json",cfg)
    s=Session(out,dict(schema=SCHEMA,profile=cfg["profile"],status="running",
        input_sha256=digest,stages=[],output=str(out)))
    s.write()
    start=time.monotonic()
    try:
        if cfg["profile"]=="numerical":
            numerical(cfg,s)
        else:
            native(cfg,s)
    except Exception as exc:
        s.record.update(status="failed",error=f"{type(exc).__name__}: {exc}")
    except BaseException as exc:
        s.record.update(status="interrupted",error=type(exc).__name__)
        raise
    else:
        s.record["status"]="complete"
    finally:
        s.record["seconds"]=time.monotonic()-start
        s.write()
    return s.record
