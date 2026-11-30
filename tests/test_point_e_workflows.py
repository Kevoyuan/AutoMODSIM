"""Verify that every direct Point-E CI installation uses the trusted CLIP pin."""
from pathlib import Path
import unittest

from automodsim.native_3d import CLIP_REVISION, CLIP_SOURCE


class PointEWorkflowTests(unittest.TestCase):
    def test_all_direct_point_e_workflows_install_verified_clip(self):
        root = Path(__file__).resolve().parents[1]
        requirements = root / "requirements-point-e-clip.txt"
        entries = [line.strip() for line in requirements.read_text().splitlines()
                   if line.strip() and not line.startswith("#")]
        self.assertEqual(entries, [f"clip @ git+{CLIP_SOURCE}.git@{CLIP_REVISION}"])
        count = 0
        for path in (root / ".github" / "workflows").glob("*.yml"):
            source = path.read_text()
            if "repository: openai/point-e" not in source:
                continue
            with self.subTest(workflow=path.name):
                count += 1
                upstream_install = source.index("-e ./upstream-point-e")
                install = source.index("--no-deps --force-reinstall -r requirements-point-e-clip.txt")
                verify = source.index("verified_clip_distribution()")
                self.assertLess(upstream_install, install)
                self.assertLess(install, verify)
        self.assertGreaterEqual(count, 6)
