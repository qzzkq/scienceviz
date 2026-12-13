"""Small end-to-end check with a local scienceviz_sim3d executable."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from compare_sim3d import Cosmology
from prepare_sim3d import matched_fields
from resolution_report import coefficients, report, sphere
from resolution_series import run


solver = None


class Refinement(unittest.TestCase):
    def test_phases_and_velocity(self):
        coords = sphere(8)
        reference = None
        for n in (8, 16, 32):
            _, delta, velocity = matched_fields(n, 8, 256, Cosmology())
            # Unit offset permits the same normalization for velocity and density.
            modes = [coefficients(1+field, coords) for field in (delta, *velocity)]
            if reference is None:
                reference = modes
            np.testing.assert_allclose(modes, reference, atol=1e-15, rtol=1e-10)

    def test_reuse_and_integrity(self):
        if solver is None:
            self.skipTest("pass the solver executable when running this file directly")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            args = (solver, path, [8, 16, 32], 256., [0.02, 0.025], False)
            run(*args)
            done = path / "8/done.json"
            original = done.stat().st_mtime_ns
            run(*args)
            self.assertEqual(original, done.stat().st_mtime_ns)
            report(path, path / "report")
            with (path / "report/spectra.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            for row in rows:
                if float(row["a"]) == 0.02:
                    self.assertLess(abs(float(row["ratio"])-1), 1e-5)
                    self.assertGreater(float(row["correlation"]), 0.999999)
            with self.assertRaisesRegex(ValueError, "different experiment"):
                run(solver, path, [8, 16, 32], 128., [0.02, 0.025], False)
            snapshot = path / "8/result/density_001.f32"
            content = bytearray(snapshot.read_bytes())
            content[-4] ^= 1
            snapshot.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "corrupt result"):
                run(*args)


if __name__ == "__main__":
    solver = Path(sys.argv.pop(1))
    unittest.main()
