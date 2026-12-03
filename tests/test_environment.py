"""Reproduce nested-venv inheritance without touching any real base environment."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sv2_data.environment import create_overlay, describe


def run(python, code):
    return subprocess.run(
        [str(python), "-I", "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()


class EnvironmentTest(unittest.TestCase):
    def test_nested_venv_repair_keeps_child_first_and_parent_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, child = root / "parent", root / "child"
            subprocess.run(
                [sys.executable, "-I", "-m", "venv", "--without-pip", str(parent)],
                check=True,
            )
            base = parent / "bin/python"
            site_dir = Path(describe(base)["package_paths"][0])
            fixture = site_dir / "sv2_parent_fixture.py"
            fixture.write_text("value = 'parent'\n")
            extra = parent / "extra"
            extra.mkdir()
            (extra / "sv2_pth_fixture.py").write_text("value = 'pth'\n")
            (site_dir / "fixture_extra.pth").write_text(str(extra) + "\n")
            before = (fixture.read_bytes(), (parent / "pyvenv.cfg").read_bytes())
            subprocess.run(
                [
                    str(base),
                    "-I",
                    "-m",
                    "venv",
                    "--system-site-packages",
                    "--without-pip",
                    str(child),
                ],
                check=True,
            )
            python = child / "bin/python"
            missing = subprocess.run(
                [str(python), "-I", "-c", "import sv2_parent_fixture"],
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(missing.returncode, 0)
            create_overlay(base, child)
            self.assertEqual(
                run(python, "import sv2_parent_fixture as p; print(p.value)"), "parent"
            )
            self.assertEqual(
                run(python, "import sv2_pth_fixture as p; print(p.value)"), "pth"
            )
            own = Path(describe(python)["package_paths"][0]) / fixture.name
            own.write_text("value = 'child'\n")
            create_overlay(base, child)
            self.assertEqual(
                run(python, "import sv2_parent_fixture as p; print(p.value)"), "child"
            )
            self.assertEqual(
                before, (fixture.read_bytes(), (parent / "pyvenv.cfg").read_bytes())
            )
            self.assertIn(
                "include-system-site-packages = false",
                (child / "pyvenv.cfg").read_text(),
            )
            receipt = json.loads((child / "sv2_base_environment.json").read_text())
            self.assertEqual(receipt["prefix"], str(parent))
            self.assertEqual(receipt["base_python"], str(base))
            with self.assertRaisesRegex(ValueError, "Refusing to modify"):
                create_overlay(base, parent)


if __name__ == "__main__":
    unittest.main()
