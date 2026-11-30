"""Static local Markdown links and distributable wheel contents."""
import argparse
from pathlib import Path
import re
from urllib.parse import unquote,urlsplit
from zipfile import ZipFile

LINK=re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
REQUIRED_WHEEL={"automodsim/worker.py","automodsim/assets/program.md",
    "automodsim/pipeline.py","automodsim/simp.py","automodsim/source_discovery.py",
    "automodsim/fine_mesh.py","automodsim/cross_problem.py"}

def broken_links(root):
    paths=[root/"README.md",root/"article"/"README.md",*sorted((root/"docs").glob("*.md"))]
    errors=[]
    for path in paths:
        body=path.read_text(encoding="utf-8")
        body=re.sub(r"(?ms)^(\x60{3,}|~{3,})[^\n]*\n.*?^\1\s*$","",body)
        for link in LINK.findall(body):
            target=urlsplit(link)
            if target.scheme or target.netloc or not target.path or target.path.startswith("/"):
                continue
            if not (path.parent/unquote(target.path)).exists():
                errors.append(f"{path.relative_to(root)}: {link}")
    return errors

def check_wheel(path):
    with ZipFile(path) as wheel:
        names=set(wheel.namelist())
    missing=REQUIRED_WHEEL-names
    if missing:
        raise ValueError(f"wheel missing files: {sorted(missing)}")
    if any(n.endswith((".safetensors",".pt",".npz",".npy")) or "checkpoint-cache" in n for n in names):
        raise ValueError("unexpected binary experiment data or model weights in wheel")
    if not any(n.endswith("/licenses/LICENSE") for n in names):
        raise ValueError("wheel missing original code license")
    return len(names)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--wheel",type=Path)
    args=parser.parse_args()
    errors=broken_links(args.root.resolve())
    if errors:
        print("\n".join(errors))
        return 1
    print("LOCAL_MARKDOWN_LINKS_OK")
    if args.wheel:
        print("WHEEL_CONTENTS_OK",check_wheel(args.wheel))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
