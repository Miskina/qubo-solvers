"""The C++ tests (tests/native/*.cpp): the annealer and the tabu search.

An editable install (uv sync) builds them next to the extension in build/<wheel tag>/ (pyproject:
tool.scikit-build.overrides) and rebuilds them when the native sources change. Skipped when they
were not built, as for a plain wheel install.
"""
import subprocess
import sys
import unittest
from pathlib import Path

BUILD = Path(__file__).resolve().parents[1] / "build"
TAG = f"cp{sys.version_info.major}{sys.version_info.minor}-*"


class NativeTests(unittest.TestCase):
    def run_binary(self, name):
        found = sorted(BUILD.glob(f"{TAG}/{name}"))
        if not found:
            self.skipTest(f"{name} is not built for this Python (editable install only)")
        result = subprocess.run([str(found[0])], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native(self):
        self.run_binary("test_native")

    def test_variants(self):
        self.run_binary("test_variants")

    def test_tabu(self):
        self.run_binary("test_tabu")


if __name__ == "__main__":
    unittest.main()
