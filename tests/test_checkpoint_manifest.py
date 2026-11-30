"""Synthetic integrity fixtures; actual model inference is tested separately."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch,Mock
from automodsim.native_3d import (verify_checkpoint,guard_clip_load,
    verified_clip_distribution,CLIP_SOURCE,CLIP_REVISION)

class CheckpointManifestTests(unittest.TestCase):
    def test_exact_bytes_and_url(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"weights.pt";p.write_bytes(b"good")
            h=hashlib.sha256(b"good").hexdigest()
            with patch("automodsim.native_3d.CHECKPOINT_MANIFEST",{"fixture":("https://example.test/weights.pt",4,h)}):
                self.assertTrue(verify_checkpoint("fixture","https://example.test/weights.pt",p)["verified"])
                with self.assertRaisesRegex(ValueError,"URL"):
                    verify_checkpoint("fixture","https://bad.test/weights.pt",p)
                p.write_bytes(b"evil")
                with self.assertRaisesRegex(ValueError,"SHA256"):
                    verify_checkpoint("fixture","https://example.test/weights.pt",p)
                p.write_bytes(b"x")
                with self.assertRaisesRegex(ValueError,"size"):
                    verify_checkpoint("fixture","https://example.test/weights.pt",p)

    def test_clip_pin_and_restore_before_deserialization(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"clip.pt";p.write_bytes(b"known")
            h=hashlib.sha256(b"known").hexdigest()
            url="https://example.test/"+h+"/clip.pt"
            original=Mock(return_value=("fixture","preprocess"))
            clip=SimpleNamespace(load=original)
            impl=SimpleNamespace(_MODELS={"fixture":url},_download=Mock(return_value=str(p)))
            with patch("automodsim.native_3d.CLIP_MANIFEST",{"fixture":url}):
                with guard_clip_load(clip,impl,t) as used:
                    with self.assertRaisesRegex(ValueError,"unapproved"):
                        clip.load("unknown")
                    original.assert_not_called()
                    p.write_bytes(b"wrong")
                    with self.assertRaisesRegex(ValueError,"SHA256"):
                        clip.load("fixture")
                    original.assert_not_called()
                    p.write_bytes(b"known")
                    self.assertEqual(clip.load("fixture",device="cpu"),("fixture","preprocess"))
                    self.assertEqual(used["fixture"]["sha256"],h)
                    original.assert_called_once_with(str(p),device="cpu",download_root=None)
            self.assertIs(clip.load,original)

    def test_clip_distribution_requires_exact_official_commit(self):
        d=Mock()
        with patch("automodsim.native_3d.metadata.distribution",return_value=d):
            d.read_text.return_value=None
            with self.assertRaisesRegex(ValueError,"pinned revision"):
                verified_clip_distribution()
            d.read_text.return_value=json.dumps(dict(url=CLIP_SOURCE+".git",
                vcs_info=dict(vcs="git",commit_id=CLIP_REVISION)))
            self.assertIs(verified_clip_distribution(),d)
            d.read_text.return_value=json.dumps(dict(url="https://other.test/CLIP",
                vcs_info=dict(vcs="git",commit_id=CLIP_REVISION)))
            with self.assertRaisesRegex(ValueError,"pinned revision"):
                verified_clip_distribution()
