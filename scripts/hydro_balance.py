"""Choose a slab layout from timings of the same gas step on each host."""

import math
from statistics import median

# The pressure reconstruction reads the third energy plane on each side.
MIN_PLANES = 3


def allocate_planes(total, costs):
    """Minimize the predicted slowest time for constant per-plane costs.

    Whole-cube times work as weights too, since the grid is common to all
    hosts. Give each extra plane to the host that would finish it first.
    """
    if not costs or total < len(costs) * MIN_PLANES:
        raise ValueError("Not enough planes for all hosts")
    if any(not math.isfinite(t) or t <= 0 for t in costs):
        raise ValueError("Expected positive finite timings")
    planes = [MIN_PLANES] * len(costs)
    for _ in range(total - sum(planes)):
        host = min(range(len(costs)), key=lambda i: (planes[i] + 1) * costs[i])
        planes[host] += 1
    return planes


def compute_cost(sample, width):
    """Estimate time per plane outside the blocking exchange callbacks."""
    steps, exchange = sample["ms"], sample["blocking_and_packing_ms"]
    if not steps or len(steps) != len(exchange):
        raise ValueError("Incomplete exchange timings")
    if any(not (0 <= wait < step) for step, wait in zip(steps, exchange)):
        raise ValueError("Invalid exchange time")
    return median(step - wait for step, wait in zip(steps, exchange)) / width


def nearby_cuts(total, first, refined):
    """Probe both sides of the measured split, keeping trials distinct."""
    radius = max(1, round(min(refined, total - refined) / 10))
    cuts = []
    if abs(refined - first) > radius // 2:
        cuts.append(refined)
    for cut in (refined - radius, refined + radius):
        cut = min(total - MIN_PLANES, max(MIN_PLANES, cut))
        if cut != first and cut not in cuts:
            cuts.append(cut)
    return cuts


def recommendation(trial, repeat, solo, local):
    """The winning trial has to beat the fastest single host twice."""
    if trial["planes"] != repeat["planes"]:
        raise ValueError("Confirmation used a different split")
    if not (trial["ok"] and repeat["ok"]):
        return {"use": "invalid"}
    result = {"planes": trial["planes"]}
    if local:
        return dict(result, use="selftest")
    best = min(solo)
    slower = max(trial["median_pair_ms"], repeat["median_pair_ms"])
    use = "pair" if slower < best else ("laptop" if solo[0] <= solo[1] else "pc")
    return dict(result, use=use, conservative_speedup=best / slower)
