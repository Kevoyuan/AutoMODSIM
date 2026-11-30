# Offline scientific research dashboard

Install the optional Plotly dependency and export one or more unpacked run directories:

```sh
python -m pip install -e '.[dashboard]'
automodsim-dashboard --run runs/native-guidance --run runs/live-research --out runs/dashboard/index.html
```

Open the HTML in a WebGL-capable browser. Plotly and the evidence arrays are embedded, so no remote API or CDN is needed. The viewer reads real archived NPZ and JSON, never generates example stress or displacement fields. Each mesh selector identifies its source path; use the load selector to inspect independent load cases, field selector for von Mises stress or displacement, rotate and zoom with the mouse, and optionally exaggerate deformation while retaining the undeformed exterior edges. The exterior stress is the adjacent tetrahedron's scalar value, not nodal stress interpolation. Stress and displacement scales are local to the selected archive/load, not globally fixed across experiments. The SDF slice selector uses raw model-grid indices and a consistent scalar range for that field. History charts omit null scores and show failures in the table. Comparisons are paired within a single experiment, not merged across differently normalized studies. Raw evidence may be large; export only the directories you wish to share.

The white background, unit-labelled axes, undeformed mesh and green/brown keep/discard labels follow DESIGN.md. This is a repository-local scientific viewer, not a hosted analytics product. The optional GitHub workflow downloads three historical real artifacts (native guidance, live LLM, and the failed native autoresearch), exports the same viewer and runs browser interactions. Those archives are subject to GitHub retention; if expired, rerun the documented experiments and export their local output instead. The workflow uploads the generated HTML and a browser screenshot. It does not publish to the internet or modify source artifacts.
