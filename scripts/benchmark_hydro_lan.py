"""Time the 256³ gas step on two CPU hosts. See docs/hydro-lan.md."""
import argparse
import ctypes as ct
import hashlib
import ipaddress
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import hydro_balance as balance

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/results/2026-12-11/cpp-256-initial.json"
FIELDS = ("rho", "mom_x", "mom_y", "mom_z", "energy", "entropy")
N = 256
STEPS = 7
HEADER = struct.pack("<8sI", b"SVZCUBE1", N)
TRANSFER = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int)
SOURCES = ["examples/hydro_lan.cpp", "src/core/grid.cpp", "src/core/hydro3d.cpp"]
HEADERS = ["examples/hydro_lan_exchange.hpp", "src/core/grid.hpp", "src/core/hydro3d.hpp",
           "src/core/hydro_block.hpp", "src/core/hydro_flux.hpp", "src/core/limiter.hpp"]
# Name, z planes on the laptop, overlap enabled. Keep the control in both series.
BASELINE = [("packed", 157, False), ("overlap", 157, True), ("overlap_rebalanced", 148, True)]
BALANCE = [("control", 157, True), ("center", 190, True), ("more_pc", 182, True),
           ("more_laptop", 198, True), ("center_repeat", 190, True)]


class Result(ct.Structure):
    _fields_ = [("elapsed", ct.c_double * STEPS), ("exchange", ct.c_double * STEPS),
                ("mass", ct.c_double), ("own_error", ct.c_double), ("halo_error", ct.c_double),
                ("rounds", ct.c_int), ("bytes", ct.c_int)]


def build(directory, cxx):
    compiler = shutil.which(cxx)
    if not compiler:
        raise ValueError("Add g++ with OpenMP to PATH or supply --cxx")
    target = directory / ("hydro.dll" if os.name == "nt" else "hydro.so")
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fopenmp", "-march=native",
             "-ffp-contract=off", "-Isrc", "-shared"]
    if os.name != "nt":
        flags.append("-fPIC")
    subprocess.run([compiler, *flags, *SOURCES, "-o", str(target)], cwd=ROOT, check=True)
    return target, Path(compiler).resolve().parent


def load(path, compiler_dir):
    if os.name == "nt":
        with os.add_dll_directory(str(compiler_dir)):
            dll = ct.CDLL(str(path))
    else:
        dll = ct.CDLL(str(path))
    dll.put_field.argtypes = [ct.c_int, ct.c_void_p]
    dll.prepare_reference.argtypes = [ct.c_int, ct.c_int, ct.POINTER(Result)]
    dll.measure_slab.argtypes = [ct.c_int] * 4 + [TRANSFER, ct.POINTER(Result)]
    return dll


def source_hash():
    digest = hashlib.sha256()
    paths = [Path(__file__), Path(balance.__file__), MANIFEST]
    for path in paths + [ROOT / name for name in SOURCES + HEADERS]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def receive(sock, view):
    while view:
        n = sock.recv_into(view)
        if not n:
            raise ConnectionError("Peer disconnected")
        view = view[n:]


def packet(sock, data):
    payload = json.dumps(data, allow_nan=False).encode("ascii")
    sock.sendall(struct.pack("!I", len(payload)) + payload)
    size = bytearray(4)
    receive(sock, memoryview(size))
    count, = struct.unpack("!I", size)
    if not 0 < count <= 32768:
        raise ValueError("Invalid control packet size")
    reply = bytearray(count)
    receive(sock, memoryview(reply))
    return json.loads(reply)


def prepare(dll, args, manifest, steps, sock=None):
    # Only one field in transit at a time. Validate it on both machines.
    buf = bytearray(N**3 * 4 + len(HEADER))
    for k, name in enumerate(FIELDS):
        filename = name + ".f32"
        if args.side == "pc":
            receive(sock, memoryview(buf))
        else:
            with (args.initial / filename).open("rb") as src:
                if src.readinto(buf) != len(buf) or src.read(1):
                    raise ValueError("Wrong file size for " + filename)
        if not buf.startswith(HEADER) or hashlib.sha256(buf).hexdigest() != manifest["sha256"][filename]:
            raise ValueError("Invalid input field: " + filename)
        if dll.put_field(k, ct.byref(ct.c_float.from_buffer(buf, len(HEADER)))):
            raise RuntimeError("Failed to load " + filename)
        if args.side == "laptop":
            sock.sendall(buf)
    del buf
    print("Six inputs verified. Computing reference...", flush=True)
    ref = Result()
    if dll.prepare_reference(args.threads, steps, ct.byref(ref)):
        raise RuntimeError("Reference failed")
    return {"mass0": ref.mass, "solo_ms": ref.elapsed[:steps]}


def exchange_callback(sock, pool, errors):
    # A null destination starts the transfer. A null source completes it.
    # Deferred I/O owns its buffers so that native storage can be reused.
    pending = None

    @TRANSFER
    def exchange(src, dst, size):
        nonlocal pending
        try:
            if not src:
                if pending is None or len(pending[2]) != size:
                    raise RuntimeError("Unexpected transfer completion")
                sending, receiving, response = pending
                sending.result()
                receiving.result()
                ct.memmove(dst, (ct.c_char * size).from_buffer(response), size)
                pending = None
            elif pending is not None:
                raise RuntimeError("Unfinished transfer")
            elif not dst:
                response = bytearray(size)
                pending = (pool.submit(sock.sendall, ct.string_at(src, size)),
                           pool.submit(receive, sock, memoryview(response)), response)
            else:
                source = memoryview((ct.c_char * size).from_address(src)).cast("B")
                target = memoryview((ct.c_char * size).from_address(dst)).cast("B")
                sent = pool.submit(sock.sendall, source)
                try:
                    receive(sock, target)
                finally:
                    sent.result()
            return 0
        except BaseException as exc:
            errors.append(exc)
            return 1

    return exchange


def measure(dll, sock, side, threads, steps, cases):
    results = {}
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        transfer = exchange_callback(sock, pool, errors)
        for name, cut, overlap in cases:
            z0, nz = (0, cut) if side == "laptop" else (cut, N - cut)
            print(f"{name}: {cut}/{N - cut} planes", flush=True)
            result = Result()
            if dll.measure_slab(z0, nz, threads, overlap, transfer, ct.byref(result)):
                if errors:
                    raise errors[0]
                raise RuntimeError("Gas step failed")
            results[name] = {
                "ms": result.elapsed[:steps], "blocking_and_packing_ms": result.exchange[:steps],
                "rounds": result.rounds, "bytes": result.bytes, "mass": result.mass,
                "own_max_abs": result.own_error, "halo_max_abs": result.halo_error,
            }
    return results


def summarize(left, right, cases, local):
    solo = [median(peer["solo_ms"]) for peer in (left, right)]
    stats = {} if local else {"solo_laptop_ms": solo[0], "solo_pc_ms": solo[1]}
    for name, cut, overlap in cases:
        x, y = left[name], right[name]
        expected = (240 if overlap else 432) * N**2 + 96 * (N + 4)**2
        for item in (x, y):
            if (item["bytes"], item["rounds"]) != (expected, 5 if overlap else 6):
                raise ValueError("Unexpected halo traffic")
            if len(item["ms"]) != len(left["solo_ms"]) or not all(
                    math.isfinite(t) and t > 0 for t in item["ms"]):
                raise ValueError("Invalid step timings")
        elapsed = median(map(max, x["ms"], y["ms"]))
        drift = abs((x["mass"] + y["mass"]) / left["mass0"] - 1)
        own = max(x["own_max_abs"], y["own_max_abs"])
        halo = max(x["halo_max_abs"], y["halo_max_abs"])
        row = {
            "planes": [cut, N - cut], "median_pair_ms": elapsed,
            "mean_series_ms": max(sum(x["ms"]), sum(y["ms"])) / len(x["ms"]),
            "bytes_each_way": expected, "rounds": x["rounds"], "mass_drift": drift,
            "own_max_abs": own, "halo_max_abs": halo, "ok": max(own, halo) <= 1e-6 and drift < 1e-6,
        }
        if not local:
            row["speedup_vs_best_solo"] = min(solo) / elapsed
        stats[name] = row
    return stats


def connect(args):
    if args.side == "pc":
        return socket.create_connection((args.laptop_ip, args.port), timeout=20,
                                        source_address=(args.pc_ip, 0))
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.laptop_ip, args.port))
        listener.listen(1)
        print(f"Ready on {args.laptop_ip}:{args.port} for {args.pc_ip}", flush=True)
        deadline = time.monotonic() + args.wait
        while time.monotonic() < deadline:
            listener.settimeout(max(0.1, deadline - time.monotonic()))
            sock, addr = listener.accept()
            if addr[0] == args.pc_ip:
                return sock
            sock.close()
        raise TimeoutError("PC did not connect")


def run_series(dll, sock, side, threads, steps, ref, args):
    local = args.side == "selftest"

    def peers(own):
        other = packet(sock, own)
        return (own, other) if side == "laptop" else (other, own)

    left, right = peers(dict(ref, threads=threads))
    solo = []
    for peer in (left, right):
        times = peer["solo_ms"]
        if len(times) != steps or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("Invalid reference timings")
        solo.append(median(times))
    summary = {}
    grid = {"summary": summary, "laptop": left, "pc": right}

    def run(cases):
        # Confirm the layout before either side enters the native halo exchange.
        splits = [cut for _, cut, _ in cases]
        if packet(sock, splits) != splits:
            raise ValueError("Different slab layouts on the two hosts")
        x, y = peers(measure(dll, sock, side, threads, steps, cases))
        left.update(x)
        right.update(y)
        summary.update(summarize(left, right, cases, local))
        return all(summary[name]["ok"] for name, _, _ in cases)

    if not args.auto_balance:
        cases = BALANCE if args.balance else BASELINE
        if args.split is not None:
            cases = [("fixed", args.split, True)]
        ok = run(cases)
        return grid, ok

    grid["auto_balance"] = {"use": "invalid"}
    first, other = balance.allocate_planes(N, solo)
    if not run([("initial", first, True)]):
        return grid, False
    costs = [balance.compute_cost(left["initial"], first),
             balance.compute_cost(right["initial"], other)]
    refined = balance.allocate_planes(N, costs)[0]
    cuts = balance.nearby_cuts(N, first, refined)
    trials = [(f"trial_{i}", cut, True) for i, cut in enumerate(cuts, 1)]
    if trials and not run(trials):
        return grid, False
    names = ["initial"] + [name for name, _, _ in trials]
    winner = min(names, key=lambda name: summary[name]["median_pair_ms"])
    best = summary[winner]
    ok = run([("confirmation", best["planes"][0], True)])
    decision = balance.recommendation(best, summary["confirmation"], solo, local)
    grid["auto_balance"] = dict(decision, winner=winner, compute_ms_per_plane=costs,
                                estimated_planes=[refined, N - refined])
    return grid, ok


def execute(args, path, compiler_dir):
    dll = load(path, compiler_dir)
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    digest = source_hash()
    local = args.side == "selftest"
    steps = 1 if local else STEPS
    if local:
        ref = prepare(dll, args, manifest, steps)
        threads = max(1, args.threads // 2)
        a, b = socket.socketpair()
        with ThreadPoolExecutor(max_workers=2) as workers, a, b:
            a.settimeout(300)
            b.settimeout(300)
            job = workers.submit(run_series, dll, b, "pc", threads, steps, ref, args)
            grid, ok = run_series(dll, a, "laptop", threads, steps, ref, args)
            if job.result() != (grid, ok):
                raise RuntimeError("The two workers disagree on the result")
    else:
        other = "pc" if args.side == "laptop" else "laptop"
        with closing(connect(args)) as sock:
            sock.settimeout(300)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            mode = [digest, args.balance, args.auto_balance, args.split]
            if packet(sock, [args.side, *mode]) != [other, *mode]:
                raise ValueError("Use the same source files and test series on both machines")
            ref = prepare(dll, args, manifest, steps, sock)
            grid, ok = run_series(dll, sock, args.side, args.threads, steps, ref, args)
    report = {
        "type": "local socketpair" if local else "LAN TCP + OpenMP",
        "source_sha256": digest, "fields_sha256": manifest["sha256"],
        "scale_factor": manifest["a_init"], "dt": 5e-5, "seed": manifest["seed"],
        "temperature_K": manifest["temperature"], "length_mpc_h": manifest["length"],
        "warmup": 1, "measured_steps": steps,
        "grids": {str(N): grid}, "ok": ok,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    print(json.dumps(grid["summary"], indent=2, allow_nan=False))
    if args.auto_balance:
        print("auto_balance", json.dumps(grid["auto_balance"], indent=2, allow_nan=False))
    if not report["ok"]:
        raise SystemExit("Field error or mass drift exceeded tolerance")
    print("PASS", report["type"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["laptop", "pc", "selftest"])
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--balance", action="store_true", help="repeat the fixed split series")
    mode.add_argument("--auto-balance", action="store_true", help="time and confirm a split for this pair")
    mode.add_argument("--split", type=int, help="repeat one split, in planes on the first host")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--laptop-ip")
    parser.add_argument("--pc-ip")
    parser.add_argument("--port", type=int, default=48266)
    parser.add_argument("--wait", type=int, default=1800)
    args = parser.parse_args()
    if sys.byteorder != "little" or ct.sizeof(ct.c_void_p) != 8:
        parser.error("use 64-bit little-endian Python")
    if args.side != "pc" and not (args.initial and args.initial.is_dir()):
        parser.error("supply --initial with the input field directory")
    if args.side != "selftest":
        if not args.laptop_ip or not args.pc_ip or args.pc_ip == args.laptop_ip:
            parser.error("specify both LAN addresses")
        for address in [args.laptop_ip, args.pc_ip]:
            ip = ipaddress.IPv4Address(address)
            if not ip.is_private or ip.is_unspecified or ip.is_loopback:
                parser.error("use the specific private IPv4 address of each machine")
    if args.out and (args.out.exists() or not args.out.parent.is_dir()):
        parser.error("choose a new output file in an existing directory")
    if args.split is not None and not balance.MIN_PLANES <= args.split <= N - balance.MIN_PLANES:
        parser.error("both hosts need at least three planes")
    if args.threads is None:
        if args.auto_balance or args.split is not None:
            args.threads = os.cpu_count() or 1
            if hasattr(os, "sched_getaffinity"):
                args.threads = len(os.sched_getaffinity(0))
        else:
            args.threads = 11 if args.side == "pc" else 10
    if args.threads < 1 or args.wait < 1 or not 1 <= args.port <= 65535:
        parser.error("invalid thread count, timeout or port")
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    with tempfile.TemporaryDirectory(prefix="hydro-lan-") as directory:
        lib, compiler_dir = build(Path(directory), args.cxx)
        if os.name == "nt":
            # Release the DLL before Windows cleans up the build directory.
            worker = multiprocessing.get_context("spawn").Process(
                target=execute, args=(args, lib, compiler_dir))
            worker.start()
            worker.join()
            if worker.exitcode:
                raise SystemExit(worker.exitcode)
        else:
            execute(args, lib, compiler_dir)


if __name__ == "__main__":
    main()
