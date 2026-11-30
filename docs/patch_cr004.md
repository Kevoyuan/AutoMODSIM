# CR-004: Trusted Point-E and CLIP checkpoint manifest

Three Point-E files are pinned to the exact byte counts and SHA256 values recorded in the previously successful fresh flagship run [46403819521](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521), artifact 15372282058. Both seed configurations agreed byte-for-byte; the independent extraction workflow [46418935359](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46418935359) printed their provenance. This is a reviewed historical reproducibility baseline, **not an independent publisher signature**. A new download with a different URL, size or digest is rejected before deserialization. The code continues to use weights_only=True for the three official Point-E state dicts.

The flagship install log recorded official CLIP revision d05afc436d78f1c48dc0dbf8e5980a9d471f35f6. Its [pinned official source](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py) supplies SHA256 in the ViT-L/14 and ViT-B/32 download URLs. The adapter verifies the installed VCS revision, actual imported package, approved URL, and downloaded CLIP bytes before passing the checked local file to the official loader. The actual dependency names, digest, token vocabulary digest, and key runtime package versions are recorded separately from the three Point-E weights. The previous rc1 archives did not record CLIP weight bytes independently, so no retroactive evidence is claimed.

After installing Point-E and its dependencies, install the exact CLIP revision:

    python -m pip install --no-deps --force-reinstall 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'

There is no permissive checksum fallback. Updating a checkpoint requires a separately reviewed manifest update. This assumes a trusted local filesystem and Python environment; hash checks and installed distribution metadata are not isolation against an attacker who can modify the code or files during execution. CLIP uses the official loader for verified upstream weights. The scoped loader wrapper assumes serial model construction.

New source/provenance fingerprints intentionally differ; use the published rc1 tag to replay historical evidence. No historical artifact, hash or scientific result is changed. Unit tests use small byte fixtures, while the separate CPU workflow verifies actual pretrained model inference and independent FEM.
