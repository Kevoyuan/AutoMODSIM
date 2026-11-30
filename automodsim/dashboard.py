"""Build a self-contained offline scientific viewer from actual NPZ/JSON evidence."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np


def mesh_record(path, label):
    with np.load(path, allow_pickle=False) as data:
        if not {"points","cells","displacement","von_mises"}.issubset(data.files):
            return None
        points = np.asarray(data["points"], dtype=float)
        cells = np.asarray(data["cells"])
        u = np.asarray(data["displacement"], dtype=float)
        stress = np.asarray(data["von_mises"], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            return None  # The viewer deliberately supports volumetric FEM only.
        if (cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype.kind not in "iu"
                or len(cells)==0 or cells.min()<0 or cells.max()>=len(points)
                or u.ndim!=3 or u.shape[:2]!=points.shape or stress.ndim!=2
                or stress.shape!=(len(cells),u.shape[2]) or u.shape[2]<1
                or not all(np.isfinite(v).all() for v in (points,u,stress))):
            raise ValueError(f"invalid FEM arrays: {path}")
        boundary={}
        for i,tet in enumerate(cells):
            for face in combinations(tet.tolist(),3):
                key=tuple(sorted(face))
                if key not in boundary:
                    boundary[key]=[1,i]
                else:
                    boundary[key][0]+=1
        if any(v[0]>2 for v in boundary.values()):
            raise ValueError(f"nonmanifold tetrahedral mesh: {path}")
        faces=[(face,v[1]) for face,v in boundary.items() if v[0]==1]
        if not faces:
            raise ValueError(f"no exterior faces: {path}")
        return dict(label=label,points=points.tolist(),cells=cells.tolist(),
                    faces=[list(f) for f,i in faces],
                    face_stress=[stress[i].tolist() for f,i in faces],
                    displacement=u.tolist(),load_count=u.shape[2],
                    max_displacement=np.linalg.norm(u,axis=1).max(axis=0).tolist(),
                    stress_p95=np.percentile(stress,95,axis=0).tolist())


def payload(roots):
    meshes=[];sdfs=[];histories=[];summaries=[]
    for i,root in enumerate(map(Path,roots)):
        if not root.is_dir():
            raise ValueError(f"not an evidence directory: {root}")
        prefix=f"{i+1}: {root.name}"
        def label(path): return f"{prefix}/{path.relative_to(root).as_posix()}"
        for path in sorted(root.rglob("*.npz")):
            if "checkpoint-cache" in path.parts:
                continue
            try:
                record=mesh_record(path,label(path))
            except (OSError,ValueError) as exc:
                raise ValueError(f"cannot read {path}: {exc}") from exc
            if record is not None:
                meshes.append(record)
        for path in sorted(root.rglob("*.npy")):
            if path.name not in ("native_sdf_xyz.npy","sdf.npy") and not path.name.endswith("_sdf.npy"):
                continue
            field=np.load(path,allow_pickle=False)
            if field.ndim!=3 or not np.isfinite(field).all():
                raise ValueError(f"invalid native XYZ SDF: {path}")
            sdfs.append(dict(label=label(path),shape=list(field.shape),values=field.tolist(),
                minimum=float(field.min()),maximum=float(field.max())))
        for path in sorted(root.rglob("history.json")):
            rows=json.loads(path.read_text())
            if not isinstance(rows,list):
                continue
            selected=[]
            for row in rows:
                if not isinstance(row,dict) or "decision" not in row:
                    continue
                value=row.get("score")
                if not isinstance(value,(int,float)) or not np.isfinite(value):
                    value=None
                selected.append(dict(id=str(row.get("id","unknown")),
                    method=str(row.get("method",row.get("strategy","unknown"))),
                    score=value,decision=str(row["decision"]),
                    error=row.get("error"),fem_calls=row.get("fem_calls"),
                    hypothesis=row.get("hypothesis"),policy=row.get("policy")))
            if selected:
                histories.append(dict(label=label(path),rows=selected))
        for path in sorted(root.rglob("summary.json")):
            data=json.loads(path.read_text())
            # Compare only named paired results that use the same local experiment.
            if isinstance(data,dict):
                rows=[]
                for name in ("neural","random","unguided","guided"):
                    v=data.get(name)
                    if isinstance(v,dict) and isinstance(v.get("metrics"),dict):
                        m=v["metrics"]
                        rows.append(dict(name=name,compliance=m.get("compliance"),
                            by_load=m.get("by_load"),fraction=m.get("fraction"),
                            fem_calls=v.get("final_fem_calls",v.get("fem_calls")),
                            soft_fem_calls=v.get("soft_fem_calls"),
                            sampling_seconds=v.get("sampling_seconds")))
                if rows:
                    summaries.append(dict(label=label(path),rows=rows))
    if not (meshes or sdfs or histories or summaries):
        raise ValueError("no supported scientific evidence found")
    return dict(meshes=meshes,sdfs=sdfs,histories=histories,summaries=summaries)


HTML=r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoMODSIM | Research evidence</title><style>
:root{color:#172938;background:#fff;font:15px/1.5 system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}main{max-width:1280px;margin:auto;padding:30px 24px}
header{border-bottom:1px solid #dce5eb;padding-bottom:18px;margin-bottom:24px}h1{font-size:30px;margin:0 0 6px}
h2{font-size:19px;margin:0 0 12px}p{margin:6px 0;color:#526577}section{border:1px solid #dce5eb;padding:18px;border-radius:10px;margin-bottom:20px;min-width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.wide{grid-column:1/-1}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end}label{display:flex;flex-direction:column;gap:4px;font-size:13px;font-weight:600;min-width:0;max-width:100%}
select,input{font:inherit;border:1px solid #aebec9;border-radius:5px;padding:5px;background:white;color:#172938;max-width:100%}
.chart{width:100%;height:390px}.mesh{height:540px}.note{font-size:12px;color:#526577;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:8px;border-bottom:1px solid #e3eaf0;vertical-align:top}th{color:#526577}td{overflow-wrap:anywhere}
.scroll{overflow:auto}.keep{color:#296951;font-weight:600}.discard{color:#845b32;font-weight:600}
@media(max-width:780px){main{padding:18px 12px}.grid{grid-template-columns:1fr}.chart{height:330px}.mesh{height:420px}}
</style></head><body><main>
<header><h1>AutoMODSIM · Research evidence</h1><p>Offline scientific viewer · recorded geometry, physical fields and algorithm decisions</p><p id="inventory" class="note"></p></header>
<div class="grid">
<section class="wide" id="compareSection"><h2>Paired experiment comparison</h2><label>Recorded experiment<select id="comparison"></select></label><div id="comparePlot" class="chart"></div><div id="compareTable" class="scroll"></div><p class="note">Compare only within one archived experiment. Soft and final FEM counts are separate; missing fields are not zero.</p></section>
<section class="wide" id="meshSection"><h2>Volumetric FEM field explorer</h2><div class="controls"><label>Experiment / file<select id="meshChoice"></select></label><label>Independent load<select id="loadChoice"></select></label><label>Field<select id="fieldChoice"><option value="stress">von Mises stress (MPa)</option><option value="displacement">Displacement magnitude (mm)</option><option value="geometry">Undeformed geometry</option></select></label><label>Deformation scale (visual only)<input id="deform" type="number" value="0" min="0" max="1000" step="10"></label><label>Show exterior edges<input id="edges" type="checkbox" checked></label></div><div id="meshPlot" class="chart mesh"></div><p id="meshNote" class="note"></p></section>
<section id="sdfSection"><h2>Native XYZ signed-distance field</h2><div class="controls"><label>Recorded SDF<select id="sdfChoice"></select></label><label>Slice normal<select id="axis"><option value="0">X</option><option value="1">Y</option><option value="2">Z</option></select></label><label>Slice index<input id="slice" type="range" min="0" max="0" value="0"></label></div><div id="slicePlot" class="chart"></div><p id="sliceNote" class="note"></p></section>
<section id="historySection"><h2>Algorithm research history</h2><label>Research run<select id="historyChoice"></select></label><div id="historyPlot" class="chart"></div><div id="historyTable" class="scroll"></div><p class="note">Scores are run-specific, not comparable across unrelated benchmarks. Failed revisions are retained in the table.</p></section>
</div></main><script>/*PLOTLY*/</script><script id="evidence" type="application/json">/*EVIDENCE*/</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('evidence').textContent), $=id=>document.getElementById(id);
const colors={keep:'#296951',discard:'#845b32'}, config={responsive:true,displaylogo:false};
const base={paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{color:'#172938',family:'system-ui'},margin:{l:65,r:25,t:20,b:55}};
function options(id,rows,fn){const s=$(id);s.replaceChildren();rows.forEach((v,i)=>{const o=document.createElement('option');o.value=i;o.textContent=fn(v);s.append(o)});}
function table(id,headers,rows){const t=document.createElement('table'),h=t.createTHead().insertRow();headers.forEach(v=>{const el=document.createElement('th');el.textContent=v;h.append(el)});const b=t.createTBody();rows.forEach(row=>{const r=b.insertRow();row.forEach((v,i)=>{const c=r.insertCell();c.textContent=v==null?'—':String(v);if(v==='keep'||v==='discard')c.className=v})});$(id).replaceChildren(t);}
const fmt=v=>typeof v==='number'&&Number.isFinite(v)?Number(v.toPrecision(6)).toString():v;
function unavailable(id){$(id).hidden=true}
$('inventory').textContent=data.meshes.length+' volumetric FEM archives · '+data.sdfs.length+' XYZ fields · '+data.histories.length+' research histories · '+data.summaries.length+' paired summaries';
function compare(){const r=data.summaries[+$('comparison').value];if(!r)return;
 Plotly.react('comparePlot',[{type:'bar',x:r.rows.map(x=>x.name),y:r.rows.map(x=>x.compliance),marker:{color:'#547f9c'},hovertemplate:'%{x}: %{y:.6g} N·mm<extra></extra>'}],{...base,yaxis:{title:'Mean compliance (N·mm)',rangemode:'tozero'}},config);
 table('compareTable',['Method','Mean C (N·mm)','Per-load C (N·mm)','Material fraction','Final FEM','Soft FEM','Sampling (s)'],r.rows.map(x=>[x.name,fmt(x.compliance),Array.isArray(x.by_load)?x.by_load.map(fmt).join(' / '):null,fmt(x.fraction),x.fem_calls,x.soft_fem_calls,fmt(x.sampling_seconds)]));}
function mesh(loadReset=false){const m=data.meshes[+$('meshChoice').value];if(!m)return;
 if(loadReset)options('loadChoice',Array.from({length:m.load_count},(_,i)=>i),i=>i===0?'Load 1 (Y)':i===1?'Load 2 (Z)':'Load '+(i+1));
 const l=+$('loadChoice').value,f=$('fieldChoice').value,scale=Math.max(0,Math.min(1000,+$('deform').value||0)),v=m.points.map((p,i)=>p.map((x,j)=>x+scale*m.displacement[i][j][l]));
 const trace={type:'mesh3d',x:v.map(p=>p[0]),y:v.map(p=>p[1]),z:v.map(p=>p[2]),i:m.faces.map(p=>p[0]),j:m.faces.map(p=>p[1]),k:m.faces.map(p=>p[2]),flatshading:true,opacity:1,name:'Exterior faces',hoverinfo:'skip'};
 if(f==='stress')Object.assign(trace,{intensity:m.face_stress.map(x=>x[l]),intensitymode:'cell',colorscale:'Viridis',cmin:0,colorbar:{title:'MPa'},showscale:true});
 else if(f==='displacement')Object.assign(trace,{intensity:m.displacement.map(x=>Math.hypot(...x.map(y=>y[l]))),intensitymode:'vertex',colorscale:'Viridis',cmin:0,colorbar:{title:'mm'},showscale:true});
 else trace.color='#94aabc';
 const traces=[trace];
 function edgeTrace(positions,color,name){const xx=[],yy=[],zz=[],seen=new Set();for(const t of m.faces){for(const [a,b] of [[t[0],t[1]],[t[0],t[2]],[t[1],t[2]]]){const k=Math.min(a,b)+':'+Math.max(a,b);if(seen.has(k))continue;seen.add(k);xx.push(positions[a][0],positions[b][0],null);yy.push(positions[a][1],positions[b][1],null);zz.push(positions[a][2],positions[b][2],null)}}return {type:'scatter3d',mode:'lines',x:xx,y:yy,z:zz,line:{color,width:1},name,hoverinfo:'skip'}}
 if($('edges').checked)traces.push(edgeTrace(v,'#536675','Exterior mesh edges'));
 if(scale>0)traces.push(edgeTrace(m.points,'#adb9c4','Undeformed mesh'));
 Plotly.react('meshPlot',traces,{...base,margin:{l:0,r:0,b:0,t:0},uirevision:m.label,scene:{aspectmode:'data',xaxis:{title:'X (mm)'},yaxis:{title:'Y (mm)'},zaxis:{title:'Z (mm)'}},showlegend:scale>0},config);
 $('meshNote').textContent=m.label+' · '+m.cells.length+' tetrahedra · load '+(l+1)+' · maximum displacement '+fmt(m.max_displacement[l])+' mm · stress P95 '+fmt(m.stress_p95[l])+' MPa. Exterior stress is the actual adjacent tetrahedron value; deformation is visually scaled only.';}
function sdf(reset=false){const r=data.sdfs[+$('sdfChoice').value];if(!r)return;const a=+$('axis').value;
 const n=r.shape[a];$('slice').max=n-1;if(reset)$('slice').value=Math.floor(n/2);const k=Math.min(n-1,+$('slice').value),axes=[0,1,2].filter(x=>x!==a),labels=['X','Y','Z'];
 const z=Array.from({length:r.shape[axes[1]]},(_,j)=>Array.from({length:r.shape[axes[0]]},(_,i)=>{const q=[0,0,0];q[a]=k;q[axes[0]]=i;q[axes[1]]=j;return r.values[q[0]][q[1]][q[2]]}));
 Plotly.react('slicePlot',[{type:'heatmap',z,zmin:r.minimum,zmax:r.maximum,colorscale:'Viridis',colorbar:{title:'SDF'},hovertemplate:'(%{x}, %{y}): %{z:.5g}<extra></extra>'}],{...base,xaxis:{title:labels[axes[0]]+' grid index'},yaxis:{title:labels[axes[1]]+' grid index',scaleanchor:'x'}},config);
 $('sliceNote').textContent=r.label+' · '+r.shape.join(' × ')+' · '+labels[a]+' slice '+k+' / '+(n-1)+'. Raw model coordinate field, not physical mm or final binary geometry.';}
function history(){const r=data.histories[+$('historyChoice').value];if(!r)return;
 Plotly.react('historyPlot',[{type:'scatter',mode:'markers+lines',connectgaps:false,x:r.rows.map(x=>x.id),y:r.rows.map(x=>x.score),marker:{size:10,color:r.rows.map(x=>colors[x.decision]||'#547f9c')},line:{color:'#a9bac6'}}],{...base,yaxis:{title:'Recorded objective (lower is better)'}},config);
 table('historyTable',['Revision','Strategy','Score','Decision','FEM','Hypothesis / error'],r.rows.map(x=>[x.id,x.method,fmt(x.score),x.decision,x.fem_calls,[x.hypothesis,x.error].filter(Boolean).join(' | ')]));}
if(data.summaries.length){options('comparison',data.summaries,r=>r.label);$('comparison').onchange=compare;compare()}else unavailable('compareSection');
if(data.meshes.length){options('meshChoice',data.meshes,r=>r.label);$('meshChoice').onchange=()=>mesh(true);for(const id of ['loadChoice','fieldChoice','deform','edges'])$(id).onchange=()=>mesh();mesh(true)}else unavailable('meshSection');
if(data.sdfs.length){options('sdfChoice',data.sdfs,r=>r.label);$('sdfChoice').onchange=()=>sdf(true);$('axis').onchange=()=>sdf(true);$('slice').oninput=()=>sdf();sdf(true)}else unavailable('sdfSection');
if(data.histories.length){options('historyChoice',data.histories,r=>r.label);$('historyChoice').onchange=history;history()}else unavailable('historySection');
</script></body></html>"""


def render(data, out):
    from plotly.offline import get_plotlyjs
    # Escape script delimiters even for untrusted archived hypothesis text.
    evidence=json.dumps(data,allow_nan=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    page=HTML.replace("/*EVIDENCE*/",evidence).replace("/*PLOTLY*/",get_plotlyjs(),1)
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        f.write(page)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,action="append",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    data=payload(args.run)
    print(render(data,args.out))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
