"""Read solver arguments from the manifest that belongs to the input cube."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def parameters(directory, target):
    manifest = directory / "initial.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf8"))
        omega = float(data["cosmology"]["omega_m"])
        expected = data["sha256"]
    else:
        # Earlier runs kept the input metadata one level above the fields.
        data = json.loads((directory.parent / "run.json").read_text(encoding="utf8"))
        omega = float(data["omega_m"])
        expected = data["input_sha256"]
    length, start = float(data["length"]), float(data["a_init"])
    if not (0 < length < math.inf and 0 < omega <= 1 and 0 < start < target < math.inf):
        raise ValueError("Invalid box length, matter fraction or output epoch")
    n = int(data["size"])
    header = struct.pack("<8sI", b"SVZCUBE1", n)
    for field in ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy"):
        path = directory / (field + ".f32")
        with path.open("rb") as stream:
            if path.stat().st_size != 12 + 4*n**3 or stream.read(12) != header:
                raise ValueError(f"Wrong cube size or header in {path}")
            digest = hashlib.sha256(header)
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected[path.name]:
            raise ValueError(f"Checksum mismatch in {path}")
    outputs = [0.025, target] if start < 0.025 < target else [target]
    return [length, omega, start, *outputs]


if __name__ == "__main__":
    print(*parameters(Path(sys.argv[1]), float(sys.argv[2])))
