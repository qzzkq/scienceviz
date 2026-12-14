"""Check slab selection without compiling the solver or allocating a 256³ grid."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_hydro_lan as lan
import hydro_balance as balance


class AllocationTests(unittest.TestCase):
    def test_unequal_hosts_in_either_order(self):
        self.assertEqual(balance.allocate_planes(256, [4095, 11484]), [189, 67])
        self.assertEqual(balance.allocate_planes(256, [11484, 4095]), [67, 189])
        self.assertEqual(balance.allocate_planes(256, [1, 1, 1]), [86, 85, 85])
        self.assertEqual(balance.allocate_planes(256, [1, 2, 4]), [147, 73, 36])

    def test_limits(self):
        self.assertEqual(balance.allocate_planes(256, [1, 1000]), [253, 3])
        self.assertEqual(balance.nearby_cuts(256, 253, 253), [252])
        self.assertEqual(balance.nearby_cuts(256, 3, 3), [4])
        for costs in ([], [0], [-1], [float("nan")], [float("inf")], [1] * 86):
            with self.assertRaises(ValueError):
                balance.allocate_planes(256, costs)

    def test_exclude_blocking_time(self):
        sample = {"ms": [12, 13, 80], "blocking_and_packing_ms": [2, 3, 0]}
        self.assertEqual(balance.compute_cost(sample, 5), 2)
        sample["blocking_and_packing_ms"][0] = 14
        with self.assertRaises(ValueError):
            balance.compute_cost(sample, 5)


class SeriesTests(unittest.TestCase):
    def simulate(self, *, repeat_delay=0, bad_halo=False, local=False):
        # Solo times suggest 128/128. In the pair, the second host takes
        # three times longer per plane. Both see the same total step time.
        def measure(dll, sock, side, threads, steps, cases):
            result = {}
            for name, cut, overlap in cases:
                work = (cut, 3 * (256 - cut))
                elapsed = max(work) + 10
                if name == "confirmation":
                    elapsed += repeat_delay
                wait = elapsed - work[side == "pc"]
                result[name] = dict(ms=[elapsed] * steps, blocking_and_packing_ms=[wait] * steps,
                                    rounds=5, bytes=22218240, mass=1, own_max_abs=0,
                                    halo_max_abs=1 if bad_halo and side == "pc" else 0)
            return result

        def run(sock, side):
            sock.settimeout(2)
            ref = {"mass0": 2, "solo_ms": [256] * 7}
            args = SimpleNamespace(auto_balance=True, side="selftest" if local else side)
            return lan.run_series(None, sock, side, 2, 7, ref, args)

        a, b = socket.socketpair()
        with patch.object(lan, "measure", measure), ThreadPoolExecutor(1) as pool, a, b:
            peer = pool.submit(run, b, "pc")
            grid, ok = run(a, "laptop")
            self.assertEqual(peer.result(), (grid, ok))
        return grid, ok

    def test_refine_and_confirm(self):
        grid, ok = self.simulate()
        self.assertTrue(ok)
        self.assertEqual(grid["summary"]["initial"]["planes"], [128, 128])
        self.assertEqual(grid["summary"]["confirmation"]["planes"], [192, 64])
        self.assertEqual(grid["auto_balance"]["use"], "pair")
        self.assertAlmostEqual(grid["auto_balance"]["conservative_speedup"], 256 / 202)

    def test_slow_repeat_and_invalid_result(self):
        grid, ok = self.simulate(repeat_delay=60)
        self.assertTrue(ok)
        self.assertEqual(grid["auto_balance"]["use"], "laptop")
        grid, ok = self.simulate(bad_halo=True)
        self.assertFalse(ok)
        self.assertEqual(grid["auto_balance"]["use"], "invalid")
        self.assertNotIn("confirmation", grid["summary"])

    def test_local_run_does_not_claim_speedup(self):
        grid, ok = self.simulate(local=True)
        self.assertTrue(ok)
        self.assertEqual(grid["auto_balance"]["use"], "selftest")
        self.assertNotIn("conservative_speedup", grid["auto_balance"])


if __name__ == "__main__":
    unittest.main()
