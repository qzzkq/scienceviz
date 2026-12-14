"""Check that MPI uses the physical box in the input metadata."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runs/mpi-nodes"))
from initial_parameters import parameters


class InputParametersTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fields = self.root / "initial"
        self.fields.mkdir()
        # A tiny fixture with a physical length unrelated to the cell count.
        raw = struct.pack("<8sI", b"SVZCUBE1", 4) + bytes(4 * 4**3)
        hashes = {}
        for name in ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy"):
            path = self.fields / (name + ".f32")
            path.write_bytes(raw)
            hashes[path.name] = hashlib.sha256(raw).hexdigest()
        self.meta = dict(size=4, length=256, a_init=0.02, cosmology={"omega_m": 0.31}, sha256=hashes)

    def test_box_and_epochs(self):
        (self.fields / "initial.json").write_text(json.dumps(self.meta))
        self.assertEqual(parameters(self.fields, 0.02005), [256, 0.31, 0.02, 0.02005])
        self.assertEqual(parameters(self.fields, 0.025), [256, 0.31, 0.02, 0.025])
        self.assertEqual(parameters(self.fields, 0.03), [256, 0.31, 0.02, 0.025, 0.03])
        with self.assertRaises(ValueError):
            parameters(self.fields, 0.02)

    def test_old_run_and_mismatched_data(self):
        old = dict(size=4, length=25, omega_m=0.3175, a_init=0.02, input_sha256=self.meta["sha256"])
        (self.root / "run.json").write_text(json.dumps(old))
        self.assertEqual(parameters(self.fields, 0.03), [25, 0.3175, 0.02, 0.025, 0.03])
        with (self.fields / "rho.f32").open("r+b") as field:
            field.seek(12)
            field.write(b"x")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            parameters(self.fields, 0.03)


if __name__ == "__main__":
    unittest.main()
