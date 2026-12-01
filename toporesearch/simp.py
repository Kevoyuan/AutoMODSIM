"""CPU SIMP + density filter + optimality criteria, with independent binary FEM."""
import argparse
from dataclasses import asdict,replace
import heapq
import json
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.linalg import spsolve,MatrixRankWarning
from scipy.spatial.distance import cdist
from scipy.ndimage import convolve

from .engine import save
from .fem import operators,traction,evaluate
from .problems import CASES,mesh,validate

PROBLEM=replace(CASES["multi_load"],fraction=0.65)


def connected_projection_3d(problem,density):
    """Deterministic 6-neighbor path and density-ranked growth at exact volume."""
    density=np.asarray(density,dtype=float)
    domain,pads=problem.domain(),problem.pads()
    if (domain.ndim!=3 or density.shape!=domain.shape or
            not np.isfinite(density).all() or not domain.all()):
        raise ValueError("expected finite rectangular 3D density")
    target=int(domain.sum()*problem.fraction)
    if target<int(pads.sum())+max(0,domain.shape[0]-2) or target>domain.sum():
        raise ValueError("infeasible discrete volume budget")
    priority=(density-density.min())/max(float(np.ptp(density)),1e-12)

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


class SIMP:
    """Full-domain tetrahedral elasticity and analytic density sensitivity.

    Physical densities are row-normalized filtered design variables. The end
    pads are overwritten with one; the volume derivative includes this.
    """
    def __init__(self,problem=PROBLEM,*,radius=1.5,power=3.,floor=1e-3):
        if (len(problem.shape)!=3
                or not (problem.name=="cantilever_3d" or problem.name.startswith("multi_load"))
                or not problem.domain().all() or not 1<=radius<=4
                or not 1<=power<=5 or not 0<floor<1):
            raise ValueError("invalid SIMP domain or parameters")
        self.problem,self.power,self.floor=problem,power,floor
        self.pad=problem.pads().ravel()
        self.free_density=~self.pad
        self.ncells=int(np.prod(problem.shape))
        coords=np.indices(problem.shape).reshape(3,-1).T
        weights=np.maximum(0,radius-cdist(coords,coords))
        self.H=csr_matrix(weights/weights.sum(axis=1,keepdims=True))
        self.dv=np.asarray(self.H.T@self.free_density.astype(float))/self.ncells
        self.dv[self.pad]=0
        points,cells,self.owners=mesh(problem.domain(),problem.spacing)
        B,D,volume=operators(points,cells,problem.young,problem.poisson)
        self.ke=(B.transpose(0,2,1)@D@B)*volume[:,None,None]
        dofs=(cells[:,:,None]*3+np.arange(3)).reshape(len(cells),-1)
        free=np.repeat(points[:,0]!=0,3)
        local=np.full(points.size,-1,dtype=int)
        local[free]=np.arange(free.sum())
        ld=local[dofs]
        rr=np.repeat(ld,dofs.shape[1],axis=1);cc=np.tile(ld,(1,dofs.shape[1]))
        self.valid=(rr>=0)&(cc>=0)
        self.rr,self.cc=rr[self.valid],cc[self.valid]
        self.ld=ld;self.n=int(free.sum())
        self.F=np.column_stack([traction(points,cells,-problem.force,a)[free]
            for a in ((1,2) if problem.name.startswith("multi_load") else (1,))])
        self.shape=problem.shape
        self.target=problem.fraction

    def physical(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(self.ncells,) or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
            raise ValueError("invalid SIMP design variables")
        x=x.copy();x[self.pad]=1
        rho=np.asarray(self.H@x);rho[self.pad]=1
        return rho

    def initial(self):
        lo,hi=.001,1.
        for _ in range(60):
            mid=(lo+hi)/2
            x=np.full(self.ncells,mid);x[self.pad]=1
            if self.physical(x).mean()>self.target:
                hi=mid
            else:
                lo=mid
        x=np.full(self.ncells,lo);x[self.pad]=1
        if abs(self.physical(x).mean()-self.target)>1e-8:
            raise ValueError("volume cap incompatible with filter and fixed pads")
        return x

    def solve(self,x):
        rho=self.physical(x)
        factor=self.floor+(1-self.floor)*rho**self.power
        scaled=self.ke*factor[self.owners,None,None]
        K=coo_matrix((scaled.reshape(self.valid.shape)[self.valid],(self.rr,self.cc)),
                     shape=(self.n,self.n)).tocsc()
        with warnings.catch_warnings():
            warnings.simplefilter("error",MatrixRankWarning)
            U=np.asarray(spsolve(K,self.F)).reshape(self.n,-1)
        if not np.isfinite(U).all() or np.max(np.abs(K@U-self.F))>1e-7:
            raise ArithmeticError("SIMP elastic equilibrium failed")
        full=np.vstack((U,np.zeros((1,U.shape[1]))))
        ue=full[np.where(self.ld<0,self.n,self.ld)]
        e=np.einsum("eil,eij,ejl->el",ue,self.ke,ue).mean(axis=1)
        cell=np.bincount(self.owners,weights=e,minlength=self.ncells)
        drho=-self.power*(1-self.floor)*rho**(self.power-1)*cell
        drho[self.pad]=0
        dc=np.asarray(self.H.T@drho);dc[self.pad]=0
        compliance=(U*self.F).sum(axis=0)
        return float(compliance.mean()),dc,rho,compliance

    def update(self,x,dc,*,move=.2):
        """OC bisection using the physical filtered-volume constraint."""
        if not 0<move<=1 or not np.isfinite(dc).all():
            raise ValueError("invalid OC update")
        lower=np.maximum(.001,x-move);upper=np.minimum(1,x+move)
        lower[self.pad]=upper[self.pad]=1
        if self.physical(lower).mean()>self.target+1e-8:
            raise ArithmeticError("OC move bound incompatible with target")
        drive=np.maximum(0,-dc)/np.maximum(self.dv,1e-20)
        lo=0.;hi=max(1.,float(drive.max())*1e8)
        for _ in range(100):
            mid=(lo+hi)/2
            candidate=np.clip(x*np.sqrt(drive/max(mid,1e-30)),lower,upper)
            candidate[self.pad]=1
            if self.physical(candidate).mean()>self.target:
                lo=mid
            else:
                hi=mid
        candidate=np.clip(x*np.sqrt(drive/max(hi,1e-30)),lower,upper)
        candidate[self.pad]=1
        return candidate


def binary(problem,density,folder):
    mask=connected_projection_3d(problem,density)
    metrics,fields=evaluate(problem,mask)
    if not metrics["feasible"]:
        raise ArithmeticError("infeasible binary projection")
    folder.mkdir()
    save(folder/"metrics.json",metrics)
    np.savez_compressed(folder/"fields.npz",**fields)
    return metrics,fields


def optimize(problem,out,iterations):
    out.mkdir()
    solver=SIMP(problem)
    x=solver.initial();trace=[];best=None
    for i in range(iterations):
        start=time.monotonic()
        value,dc,rho,loads=solver.solve(x)
        m,f=binary(problem,rho.reshape(problem.shape),out/f"step_{i:03d}")
        row=dict(step=i,soft_fem_calls=1,binary_fem_calls=1,soft_compliance=value,
            soft_by_load=loads.tolist(),soft_fraction=float(rho.mean()),binary_compliance=m["compliance"],
            seconds=time.monotonic()-start)
        trace.append(row);save(out/"trace.json",trace)
        if best is None or m["compliance"]<best["compliance"]:
            best=m
            np.savez_compressed(out/"best.npz",**f)
        if i+1<iterations:
            x=solver.update(x,dc)
    result=dict(method="simp",soft_fem_calls=iterations,binary_fem_calls=iterations,
                total_fem_calls=2*iterations,best=best)
    save(out/"summary.json",result)
    return result


def reference(problem,out,budget,seed,method):
    out.mkdir();rng=np.random.default_rng(seed);trace=[];best=None;energy=None;mask=None
    kernel=np.zeros((3,3,3))
    kernel[0,1,1]=kernel[2,1,1]=kernel[1,0,1]=kernel[1,2,1]=kernel[1,1,0]=kernel[1,1,2]=1
    for i in range(budget):
        priority=rng.random(problem.shape)
        if method=="energy" and energy is not None:
            e=energy/max(float(energy.max()),1e-12)
            priority=.1*priority+.3*mask+e+convolve(e,kernel,mode="constant")/6
        m,f=binary(problem,priority,out/f"step_{i:03d}")
        trace.append(dict(step=i,binary_fem_calls=1,binary_compliance=m["compliance"]))
        save(out/"trace.json",trace)
        if best is None or m["compliance"]<best["compliance"]:
            best=m;energy=f["cell_energy"];mask=f["mask"]
            np.savez_compressed(out/"best.npz",**f)
    result=dict(method=method,soft_fem_calls=0,binary_fem_calls=budget,total_fem_calls=budget,best=best)
    save(out/"summary.json",result)
    return result


def convergence(problem,mask,out,levels=(1,2)):
    """Re-mesh exactly the frozen binary geometry; never re-optimize it."""
    out.mkdir();rows=[]
    for level in levels:
        refined=mask
        for axis in range(3):
            refined=np.repeat(refined,level,axis=axis)
        p=replace(problem,shape=tuple(n*level for n in problem.shape),spacing=problem.spacing/level)
        m,f=evaluate(p,refined)
        if not m["feasible"]:
            raise ArithmeticError("refined geometry failed")
        np.savez_compressed(out/f"level_{level}.npz",**f)
        rows.append(dict(level=level,spacing=p.spacing,volume=m["volume_mm3"],
                         compliance=m["compliance"],by_load=m["by_load"],
                         tetrahedra=len(f["cells"]),fem_calls=1))
        save(out/"summary.json",rows)
    return rows


def run(out,*,iterations=6,seeds=(11,29)):
    if not 2<=iterations<=30 or not seeds or len(set(seeds))!=len(seeds) or min(seeds)<0:
        raise ValueError("invalid study settings")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    save(out/"config.json",dict(problem=asdict(PROBLEM),iterations=iterations,seeds=seeds,
        radius_cells=1.5,power=3,floor=.001,move=.2,
        counting="one soft or binary stiffness solve with both RHS counts as one; refinement separate"))
    rows=[]
    # SIMP has deterministic initialization: run once, not repeated as independent samples.
    s=optimize(PROBLEM,out/"simp",iterations)
    rows.append(s)
    for seed in seeds:
        for method in ("random","energy"):
            row=reference(PROBLEM,out/f"{method}_{seed}",2*iterations,seed,method)
            row["seed"]=seed;rows.append(row)
    with np.load(out/"simp"/"best.npz",allow_pickle=False) as f:
        levels=convergence(PROBLEM,f["mask"],out/"simp_convergence",levels=(1,2,3))
    result=dict(rows=rows,convergence=levels,
                comparison_calls=sum(r["total_fem_calls"] for r in rows),refinement_calls=len(levels))
    save(out/"summary.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--iterations",type=int,default=6)
    parser.add_argument("--seeds",type=int,nargs="+",default=[11,29])
    args=parser.parse_args()
    print(json.dumps(run(args.out,iterations=args.iterations,seeds=tuple(args.seeds)),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
