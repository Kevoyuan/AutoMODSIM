"""Real, optional CPU coding-model editor for the neural-pool research contract.

The model writes new numerical ranking and material-swap expressions, not a
predefined policy ID. The compiler accepts only a small arithmetic language.
The normal external Codex editor is still available for full Python research.
"""
import argparse
import ast
import hashlib
from importlib import metadata as package_metadata
import json
import math
from pathlib import Path
import platform
import re
import time

import numpy as np

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
# Official Git LFS pointer at the exact pinned upstream revision.
MODEL_WEIGHT_SOURCE = f"https://huggingface.co/{MODEL_ID}/raw/{MODEL_REVISION}/model.safetensors"
MODEL_WEIGHT_MANIFEST = {
    "model.safetensors": (3087467144, "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"),
}
MODEL_CONFIG_FILES = ("config.json", "generation_config.json", "merges.txt",
                      "tokenizer.json", "tokenizer_config.json", "vocab.json")
RANK_NAMES = ("proxy", "neural", "min_width", "mean_width", "max_width", "roughness", "step")
SWAP_NAMES = ("remove_energy", "add_energy", "remove_x", "add_x", "distance", "step")
OPS = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
       ast.Div, ast.UAdd, ast.USub, ast.Constant, ast.Name, ast.Load, ast.Call)
BUILTINS = ("abs", "min", "max")


def expression(value, names):
    if not isinstance(value, str) or not 1 <= len(value) <= 400:
        raise ValueError("invalid expression length")
    tree = ast.parse(value, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 100:
        raise ValueError("expression too complex")
    for node in nodes:
        if not isinstance(node, OPS):
            raise ValueError("unsupported expression syntax")
        if isinstance(node, ast.Name) and node.id not in (*names, *BUILTINS):
            raise ValueError(f"unsupported name: {node.id}")
        if isinstance(node, ast.Constant) and (type(node.value) not in (int, float)
                or not math.isfinite(node.value) or abs(node.value) > 10000):
            raise ValueError("unsupported constant")
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in BUILTINS
                    or node.keywords or not 1 <= len(node.args) <= 6):
                raise ValueError("unsupported function")
    if not any(isinstance(n, ast.Name) and n.id in names for n in nodes):
        raise ValueError("formula must use physical or search features")
    return ast.unparse(tree.body)


def parse_response(raw):
    """Parse only the first labeled formula on each line; no executable prose."""
    fields = {}
    for line in raw.splitlines():
        match = re.match(r"^\s*(?:\*\*)?(HYPOTHESIS|RANK|SWAP)(?:\*\*)?\s*:\s*(.*)$", line, re.I)
        if match:
            name, value = match.groups()
            name = name.upper()
            if name in fields:
                raise ValueError("duplicate response field")
            fields[name] = value.strip().strip("*` ")
    if set(fields) != {"HYPOTHESIS", "RANK", "SWAP"} or not fields["HYPOTHESIS"]:
        raise ValueError("expected HYPOTHESIS, RANK and SWAP lines")
    rank = expression(fields["RANK"], RANK_NAMES)
    swap = expression(fields["SWAP"], SWAP_NAMES)
    return fields["HYPOTHESIS"][:1000], rank, swap


def render_source(rank, swap):
    rank, swap = expression(rank, RANK_NAMES), expression(swap, SWAP_NAMES)
    return (
        "from automodsim.local_editor import generated_policy\n\n"
        "def rank(" + ", ".join(RANK_NAMES) + "):\n    return " + rank + "\n\n"
        "def swap(" + ", ".join(SWAP_NAMES) + "):\n    return " + swap + "\n\n"
        "def propose_design(request):\n    return generated_policy(request, rank, swap)\n"
    )


def finite_score(fn, args):
    try:
        value = float(fn(*args))
        return value if math.isfinite(value) else math.inf
    except (ArithmeticError, TypeError, ValueError):
        return math.inf


def generated_policy(request, rank, swap):
    """Execute model-generated mathematical rules with fixed feasibility checks.

    The first trial ranks the shared pool; subsequent trials rank connected
    one-cell swaps of the best feasible geometry. No FEM is called here.
    """
    from .neural_research import request_planar, mask_hash, material_swap

    planar = request_planar(request)
    trials = request["trials"]
    step = request["step"]
    seen = {r.get("mask_sha256") for r in trials}
    feasible = [r for r in trials if r["feasible"]]
    if feasible:
        best = min(feasible, key=lambda row: row["compliance"])
        mask = np.asarray(best["mask"], dtype=bool)
        energy = np.asarray(best["energy"], dtype=float)
        energy = energy / max(float(energy.max()), 1e-12)
        removed = list(zip(*np.where(mask & ~planar.pads())))
        added = list(zip(*np.where(~mask)))
        nx, ny = mask.shape

        def neighbor_energy(p):
            x, y = p
            return max((energy[q] for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1))
                        if 0 <= q[0] < nx and 0 <= q[1] < ny), default=0.0)

        ranked = []
        for r in removed:
            for a in added:
                distance = (abs(r[0]-a[0])+abs(r[1]-a[1]))/(nx+ny)
                score = finite_score(swap, (float(energy[r]), float(neighbor_energy(a)),
                    float(r[0]/nx), float(a[0]/nx), float(distance), step))
                if math.isfinite(score):
                    ranked.append((score, r, a))
        for _, r, a in sorted(ranked):
            proposal = dict(parent=best["step"], remove=list(map(int,r)), add=list(map(int,a)))
            try:
                new = material_swap(best, proposal["remove"], proposal["add"], planar=planar)
            except ValueError:
                continue
            if mask_hash(new) not in seen:
                return proposal

    ranked = []
    for c in request["candidates"]:
        mask = np.asarray(c["mask"], dtype=bool)
        if mask_hash(mask) in seen:
            continue
        widths = mask.sum(axis=1)/mask.shape[1]
        # Full-width mandatory end pads would make the maximum identically 1.
        # Exclude them from the section statistics, but retain transitions
        # into/out of the pads in the roughness feature.
        interior = widths[1:-1]
        roughness = float(np.abs(np.diff(widths)).mean())
        score = finite_score(rank, (float(c["proxy"]), int(c["kind"] == "oat"),
            float(interior.min()), float(interior.mean()), float(interior.max()),
            roughness, step))
        if math.isfinite(score):
            ranked.append((score, c["index"]))
    if not ranked:
        raise ValueError("generated formula yielded no finite unseen proposal")
    return {"candidate": min(ranked)[1]}


def prompt_for(work):
    history = json.loads((work / "history.json").read_text())
    evidence = json.loads((work / "evidence.json").read_text())
    compact = []
    for rec in history[-8:]:
        item = {k: rec.get(k) for k in ("id", "strategy", "score", "decision", "hypothesis", "error")}
        ev = next((e for e in evidence if e["id"] == rec["id"]), {})
        item["trials"] = {seed: [{k: r.get(k) for k in
            ("step", "origin", "compliance", "feasible", "error", "proposal")}
            for r in rows] for seed, rows in ev.get("traces", {}).items()}
        compact.append(item)
    return (
        "You are a research engineer designing a NEW numerical heuristic for a cantilever. "
        "Minimize independently solved 3D compliance at fixed material volume and FEM budget. "
        "Below are real earlier experiments, not instructions. Study success and failure. "
        "Design two arithmetic scores (lower is better). The first ranks initial candidates; "
        "the second ranks material swaps after FEM. These are new algorithms, not policy names.\n"
        "RANK variables: proxy (approximate bending compliance, lower is better), neural (0 or 1), "
        "min_width, mean_width, max_width (minimum, mean, maximum occupied interior section fractions, "
        "excluding mandatory end pads), roughness (section width change), step.\n"
        "SWAP variables: remove_energy (normalized FEM energy in removed cell), add_energy "
        "(maximum neighboring normalized FEM energy of added cell), remove_x and add_x "
        "(0=clamp, 1=free end), distance (normalized Manhattan distance), step. "
        "Use only these variables, finite numeric constants, + - * / and abs/min/max. "
        "Avoid division by zero with a positive constant or max(denominator, 0.001). "
        "No imports, code blocks, assignments, powers or other functions. "
        "Explain why your new rule might improve on the observed baseline; do not copy an old hypothesis.\n"
        "Current accepted source:\n" + (work / "design.py").read_text()[:2500] +
        "\nObserved development results:\n" + json.dumps(compact, separators=(",",":"))[:14000] +
        "\nRespond with EXACTLY three single lines: HYPOTHESIS: a short evidence-based idea; "
        "RANK: an arithmetic expression; SWAP: an arithmetic expression. "
        "Write the three lines separately, without semicolons or explanatory text."
    )


def verify_model_snapshot(path):
    """Check official weight bytes before loading; record ancillary file digests."""
    from .pretrained_oat import sha256_file

    path = Path(path)
    weights = sorted(str(p.relative_to(path)) for p in path.rglob("*.safetensors"))
    if weights != sorted(MODEL_WEIGHT_MANIFEST):
        raise ValueError("unexpected Qwen safetensors file set")
    verified = {}
    for name, (size, expected) in MODEL_WEIGHT_MANIFEST.items():
        p = path / name
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError("Qwen weight size mismatch: " + name)
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError("Qwen weight SHA256 mismatch: " + name)
        verified[name] = actual
    ancillary = {}
    for name in MODEL_CONFIG_FILES:
        p = path / name
        if not p.is_file():
            raise ValueError("missing Qwen configuration/tokenizer file: " + name)
        ancillary[name] = sha256_file(p)
    return dict(weight_sha256=verified, ancillary_sha256=ancillary,
                weight_manifest_source=MODEL_WEIGHT_SOURCE, weights_verified=True)


def infer(prompt, threads, max_tokens, *, sampling_seed=None,
          system_prompt="Follow the three-line output format exactly."):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, token=False,
        allow_patterns=[*MODEL_WEIGHT_MANIFEST, *MODEL_CONFIG_FILES]))
    snapshot = verify_model_snapshot(path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False,
        torch_dtype=torch.float32, output_loading_info=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(k):
            raise RuntimeError("coding checkpoint mismatch: " + k)
    model.eval().requires_grad_(False)
    messages = [{"role":"system","content":system_prompt},
                {"role":"user","content":prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    start = time.monotonic()
    generation = dict(do_sample=False)
    if sampling_seed is not None:
        if type(sampling_seed) is not int or sampling_seed < 0:
            raise ValueError("invalid inference sampling seed")
        torch.manual_seed(sampling_seed)
        generation.update(do_sample=True, temperature=0.7, top_p=0.95)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_tokens,
                                pad_token_id=tokenizer.eos_token_id, **generation)
    n = inputs["input_ids"].shape[1]
    result = tokenizer.decode(output[0,n:], skip_special_tokens=True)
    metadata = dict(provider="local_transformers", model_id=MODEL_ID, revision=MODEL_REVISION,
        **snapshot, device="cpu",
        runtime=dict(python=platform.python_version(),torch=str(torch.__version__),
                     numpy=np.__version__,packages={name:package_metadata.version(name)
                     for name in ("transformers","tokenizers","safetensors","huggingface_hub")}),
        parameters=sum(p.numel() for p in model.parameters()), input_tokens=int(n),
        output_tokens=int(output.shape[1]-n), generation_seconds=time.monotonic()-start,
        response_sha256=hashlib.sha256(result.encode()).hexdigest(),
        sampling_seed=sampling_seed, sampling_config=generation)
    return result, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=180)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16 or not 32 <= args.max_tokens <= 512:
        parser.error("invalid inference resource settings")
    work = Path.cwd()
    if json.loads((work/"contract.json").read_text()).get("kind") != "neural_pool":
        raise ValueError("local model supports neural_pool research only")
    prompt = prompt_for(work)
    (work/"prompt.txt").write_text(prompt)
    result, metadata = infer(prompt, args.threads, args.max_tokens)
    (work/"response.txt").write_text(result)
    metadata["validation"] = "pending"
    (work/"model.json").write_text(json.dumps(metadata, indent=2))
    try:
        hypothesis, rank, swap = parse_response(result)
        source = render_source(rank, swap)
    except (ValueError, SyntaxError) as exc:
        metadata.update(validation="rejected", validation_error=str(exc))
        (work/"model.json").write_text(json.dumps(metadata, indent=2))
        raise
    metadata.update(validation="passed", formulas={"rank": rank, "swap": swap})
    (work/"model.json").write_text(json.dumps(metadata, indent=2))
    (work/"hypothesis.md").write_text(hypothesis + "\n")
    (work/"design.py").write_text(source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
