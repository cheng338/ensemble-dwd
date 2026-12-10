"""Verify the package pair and its release installation instructions."""
from pathlib import Path
import re
import tomllib
import unittest

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import dwd
import ensemble_dwd


ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadataTests(unittest.TestCase):
    def test_flit_build_requirement_is_open_above_the_minimum(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        requirements = [Requirement(value) for value in metadata["build-system"]["requires"]]
        flit = [req for req in requirements if canonicalize_name(req.name) == "flit-core"]
        self.assertEqual(flit, [Requirement("flit_core>=3.9,!=4.0.0,!=4.0.1")])

    def test_threadpoolctl_floor_is_a_direct_runtime_requirement(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("threadpoolctl>=3.7.0", metadata["project"]["dependencies"])

    def test_rights_notice_is_in_package_metadata_and_source_archive(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(metadata["project"]["license"], {"file": "LICENSE"})
        self.assertIn("LICENSE", metadata["tool"]["flit"]["sdist"]["include"])
        notice = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Copyright 2026 Chang Cheng", notice)
        self.assertIn("All Rights Reserved.", notice)
        self.assertIn("has not yet been selected or granted", notice)
        self.assertFalse(any("OSI Approved" in value
                             for value in metadata["project"]["classifiers"]))

    def test_release_pair_matches_dependency_and_installation_guide(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        dependencies = [value for value in metadata["project"]["dependencies"]
                        if value.startswith("dwd")]
        self.assertEqual(dependencies, ["dwd>=2.0.3.dev13"])
        self.assertTrue(Requirement(dependencies[0]).specifier.contains(
            dwd.__version__, prereleases=True))
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f"version: {ensemble_dwd.__version__}", citation.splitlines())
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"`{dependencies[0]}`", readme)

    def test_installation_guide_released_wheel_example(self):
        guide = (ROOT / "docs" / "dwd-compatibility.md").read_text(encoding="utf-8")
        example_wheels = re.findall(r"dist/(ensemble_dwd-[^\s]+\.whl)", guide)
        self.assertEqual(example_wheels, ["ensemble_dwd-0.4.1-py3-none-any.whl"])

    def test_published_dwd_version_and_both_wheel_hashes_are_locked(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        lock = (ROOT / "requirements-dwd.txt").read_text(encoding="utf-8")
        lines = [line.strip() for line in lock.splitlines()
                 if line.strip() and not line.startswith("#")]
        self.assertEqual(lines[0].removesuffix("\\").strip(), "dwd==2.0.2")
        hashes = re.findall(r"--hash=sha256:([a-f0-9]{64})", lock)
        self.assertEqual(len(hashes), 2)
        self.assertEqual(len(set(hashes)), 2)
        self.assertIn("requirements-dwd.txt", metadata["tool"]["flit"]["sdist"]["include"])
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        guide = (ROOT / "docs" / "dwd-compatibility.md").read_text(encoding="utf-8")
        self.assertIn("](docs/dwd-compatibility.md#staged-release-installation)", readme)
        release_archive = "releases/download/v0.4.1/ensemble_dwd-0.4.1.tar.gz"
        github_assets = "https://github.com/cheng338/dwd/releases/expanded_assets/v2.0.2"
        for instructions, wheel_source in ((readme, github_assets), (guide, "wheels")):
            self.assertIn(release_archive, instructions)
            self.assertIn(
                f"python -m pip install --no-index --find-links {wheel_source} "
                "--no-deps --force-reinstall --require-hashes -r requirements-dwd.txt"
                "\npython -m pip install .",
                instructions,
            )


if __name__ == "__main__":
    unittest.main()
