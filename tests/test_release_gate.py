"""Release publication preconditions; no GitHub mutation in tests."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.release_gate import check_run, version_tag, prepare_evidence


class ReleaseGateTests(unittest.TestCase):
    def test_candidate_tag(self):
        self.assertEqual(version_tag("1.0.0rc2"), "v1.0.0-rc.2")
        for value in ("1.0.0", "1.0.0rc0", "1.0.0rc2+local"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                version_tag(value)

    def test_exact_main_flagship(self):
        repo = "owner/repo"
        sha = "a"*40
        valid = dict(path=".github/workflows/flagship-live-demo.yml",
                     head_sha=sha, head_branch="main", status="completed", conclusion="success",
                     repository={"full_name":repo}, head_repository={"full_name":repo})
        check_run(valid, sha, repo)
        for key, value in (("head_sha","b"*40), ("conclusion","failure"),
                           ("head_branch","feature"), ("path",".github/workflows/ci.yml"),
                           ("head_repository",{"full_name":"other/repo"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_run(dict(valid, **{key:value}), sha, repo)

    def test_evidence_packaging_rejects_replay_and_wrong_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence, assets = root/"evidence", root/"assets"
            evidence.mkdir(); assets.mkdir()
            pipeline = evidence/"pipeline.json"
            record = dict(status="complete", editor_invoked=True,
                          stages=[dict(status="complete", source="archived")])
            pipeline.write_text(json.dumps(record))
            (evidence/"report.html").write_text("x"*10001)
            (assets/"automodsim-1.0.0rc1-py3-none-any.whl").touch()
            (assets/"automodsim-1.0.0rc1.tar.gz").touch()
            with self.assertRaisesRegex(ValueError,"replayed"):
                prepare_evidence(evidence, assets, "a"*40, "123", "1.0.0rc2")
            record["stages"][0]["source"] = "new"
            pipeline.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,"version mismatch"):
                prepare_evidence(evidence, assets, "a"*40, "123", "1.0.0rc2")
            for path in list(assets.iterdir()):
                path.unlink()
            (assets/"automodsim-1.0.0rc2-py3-none-any.whl").touch()
            (assets/"automodsim-1.0.0rc2.tar.gz").touch()
            prepare_evidence(evidence, assets, "a"*40, "123", "1.0.0rc2")
            self.assertTrue((assets/"flagship-evidence.tar.gz").is_file())
            self.assertEqual(json.loads((assets/"evidence-manifest.json").read_text())["source_sha"],"a"*40)
