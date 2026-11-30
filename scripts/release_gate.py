"""Fail-closed, exact-commit release gate for research previews."""
import argparse
import json
from pathlib import Path
import re
import shutil
import tarfile


def candidate_version(root):
    text = (Path(root) / "pyproject.toml").read_text(encoding="utf-8")
    versions = re.findall(r'^version\s*=\s*"([^"]+)"\s*$', text, re.M)
    if len(versions) != 1:
        raise ValueError("expected one candidate version")
    version_tag(versions[0])
    return versions[0]


def version_tag(version):
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)rc([1-9]\d*)", version)
    if not match:
        raise ValueError("expected explicit rc candidate version")
    major, minor, patch, candidate = match.groups()
    return f"v{major}.{minor}.{patch}-rc.{candidate}"


def check_run(run, sha, repository):
    if (run.get("path") != ".github/workflows/flagship-live-demo.yml"
            or run.get("head_sha") != sha
            or run.get("head_branch") != "main"
            or run.get("status") != "completed"
            or run.get("conclusion") != "success"
            or run.get("repository", {}).get("full_name") != repository
            or run.get("head_repository", {}).get("full_name") != repository):
        raise ValueError("flagship run is not successful exact-commit main evidence")


def prepare_evidence(evidence, assets, sha, run_id, version):
    evidence, assets = Path(evidence), Path(assets)
    manifests = list(evidence.rglob("pipeline.json"))
    if len(manifests) != 1:
        raise ValueError("expected one flagship pipeline manifest")
    pipeline = json.loads(manifests[0].read_text())
    stages = pipeline.get("stages", [])
    if (pipeline.get("status") != "complete" or pipeline.get("editor_invoked") is not True
            or not stages or not all(s.get("status") == "complete" and s.get("source") == "new" for s in stages)):
        raise ValueError("flagship is incomplete or contains replayed stages")
    report = manifests[0].with_name("report.html")
    if not report.is_file() or report.stat().st_size <= 10000:
        raise ValueError("missing flagship report")
    if any(p.is_symlink() or "checkpoint-cache" in p.parts
           or p.suffix.lower() in (".pt", ".pth", ".safetensors", ".bin")
           for p in evidence.rglob("*")):
        raise ValueError("unexpected symlink, model weight or checkpoint cache in evidence")
    wheels, sdists = list(assets.glob("*.whl")), list(assets.glob("*.tar.gz"))
    if (len(wheels) != 1 or len(sdists) != 1
            or not wheels[0].name.startswith(f"automodsim-{version}-")
            or sdists[0].name != f"automodsim-{version}.tar.gz"):
        raise ValueError("candidate build version mismatch")
    shutil.copyfile(report, assets / "flagship-report.html")
    with tarfile.open(assets / "flagship-evidence.tar.gz", "w:gz") as archive:
        archive.add(evidence, arcname="flagship")
    manifest = dict(version=version, tag=version_tag(version), source_sha=sha,
                    flagship_run_id=str(run_id), pipeline_status=pipeline["status"],
                    editor_invoked=True)
    (assets / "evidence-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("version", "tag", "check-run", "prepare"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--run-json", type=Path)
    parser.add_argument("--sha")
    parser.add_argument("--repository")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    version = candidate_version(args.root)
    if args.command == "version":
        print(version)
    elif args.command == "tag":
        print(version_tag(version))
    elif args.command == "check-run":
        check_run(json.loads(args.run_json.read_text()), args.sha, args.repository)
    else:
        prepare_evidence(args.evidence, args.assets, args.sha, args.run_id, version)


if __name__ == "__main__":
    main()
