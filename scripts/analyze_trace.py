"""Experiment A1 helper: quantify GPU idle gap and communication overlap from a trace.

key_averages() gives per-kernel totals but cannot answer the two questions that
decide later experiments:

  1. How much of the step is the GPU idle? (idle -> data loading is exposed -> do B5)
  2. Do NCCL kernels overlap with compute kernels, or are they exposed?

Both need the timeline, so this walks the chrome trace's GPU-stream events and
merges their intervals.

Usage:
    uv run python scripts/analyze_trace.py out/prof/a1_baseline.json
"""

from __future__ import annotations

import json
import sys


def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of possibly-overlapping [start, end) intervals."""
    if not intervals:
        return []
    intervals.sort()
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def total(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in intervals)


def main(path: str) -> None:
    with open(path) as f:
        trace = json.load(f)
    events = trace["traceEvents"]

    # GPU kernel events live on streams; identify them by category.
    kernels, comms = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        s, d = e.get("ts", 0), e.get("dur", 0) or 0
        name = e.get("name", "")
        kernels.append((s, s + d))
        if "nccl" in name.lower():
            comms.append((s, s + d))

    if not kernels:
        print("no GPU kernel events found — is this a CUDA-activity trace?")
        return

    merged = merge(list(kernels))
    span = merged[-1][1] - merged[0][0]
    busy = total(merged)
    idle = span - busy

    comm_merged = merge(list(comms))
    comm_time = total(comm_merged)
    # Time where a comm kernel runs and nothing else does = exposed communication.
    compute_only = merge([iv for iv in kernels if iv not in set(comms)])
    exposed = 0.0
    for cs, ce in comm_merged:
        overlap = sum(max(0.0, min(ce, e) - max(cs, s)) for s, e in compute_only)
        exposed += max(0.0, (ce - cs) - overlap)

    print(f"file: {path}")
    print(f"GPU kernel events: {len(kernels)}   NCCL events: {len(comms)}")
    print(f"timeline span      : {span / 1000:9.1f} ms")
    print(f"GPU busy (merged)  : {busy / 1000:9.1f} ms  ({busy / span * 100:5.2f}%)")
    print(f"GPU idle gap       : {idle / 1000:9.1f} ms  ({idle / span * 100:5.2f}%)")
    print(f"NCCL kernel time   : {comm_time / 1000:9.1f} ms  ({comm_time / span * 100:5.2f}%)")
    print(f"  of which exposed : {exposed / 1000:9.1f} ms  ({exposed / span * 100:5.2f}%)")
    if comm_time:
        print(f"  overlap ratio    : {(1 - exposed / comm_time) * 100:5.1f}% hidden behind compute")

    print("\ndecision inputs:")
    print(f"  B5 (data prefetch) worth doing? idle {idle / span * 100:.2f}% "
          f"-> {'YES (>5%)' if idle / span * 100 > 5 else 'NO (<5%), skip'}")
    print(f"  C5 (no reshard) expected gain?  exposed comm {exposed / span * 100:.2f}% "
          f"-> {'meaningful' if exposed / span * 100 > 3 else 'small'}")

    # Largest idle gaps: a few big ones point at sync points, many small ones at launch overhead.
    gaps = [(merged[i + 1][0] - merged[i][1], merged[i][1]) for i in range(len(merged) - 1)]
    gaps.sort(reverse=True)
    print(f"\nlargest idle gaps (ms): {[round(g / 1000, 2) for g, _ in gaps[:8]]}")
    print(f"number of gaps: {len(gaps)}   "
          f"mean gap: {sum(g for g, _ in gaps) / max(len(gaps), 1) / 1000:.3f} ms")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/prof/a1_baseline.json")
