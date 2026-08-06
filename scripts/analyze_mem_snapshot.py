"""Experiment A2 helper: summarize a CUDA memory snapshot without a browser.

pytorch.org/memory_viz is the interactive way to read these, but for the experiment
log we only need the numbers: peak, the largest allocation sizes, and whether the
full-size logits-shaped tensors the hand-written cross_entropy is supposed to
materialize actually show up.

Usage:
    uv run python scripts/analyze_mem_snapshot.py out/prof/a2_baseline.pickle
"""

from __future__ import annotations

import collections
import pickle
import sys

GB = 1024 ** 3
MB = 1024 ** 2


def main(path: str) -> None:
    with open(path, "rb") as f:
        snap = pickle.load(f)

    segs = snap.get("segments", [])
    reserved = sum(s["total_size"] for s in segs)
    live = [b["size"] for s in segs for b in s["blocks"]
            if b["state"] == "active_allocated"]
    print(f"file: {path}")
    print(f"segments: {len(segs)}   reserved: {reserved / GB:.2f} GB")
    print(f"live allocated blocks: {len(live)}   sum: {sum(live) / GB:.2f} GB")
    live.sort(reverse=True)
    print(f"top live blocks (MB): {[round(b / MB, 1) for b in live[:10]]}")

    traces = snap.get("device_traces") or []
    tr = traces[0] if traces else []
    if not tr:
        print("\n(no device trace in snapshot)")
        return

    # Replay the trace to find the peak and which allocations are live at it.
    cur = peak = 0
    peak_i = 0
    live_at = {}
    peak_live = {}
    for i, e in enumerate(tr):
        act, size = e["action"], e.get("size", 0)
        if act == "alloc":
            cur += size
            live_at[e.get("addr")] = size
        elif act in ("free_completed", "free_requested"):
            if act == "free_completed":
                cur -= size
                live_at.pop(e.get("addr"), None)
        if cur > peak:
            peak, peak_i = cur, i
            peak_live = dict(live_at)

    print(f"\ntrace events: {len(tr)}")
    print(f"reconstructed peak: {peak / GB:.2f} GB (event {peak_i}/{len(tr)})")

    at_peak = sorted(peak_live.values(), reverse=True)
    print(f"blocks live at peak: {len(at_peak)}   sum {sum(at_peak) / GB:.2f} GB")
    print(f"top blocks at peak (MB): {[round(b / MB, 1) for b in at_peak[:12]]}")

    # How much of the peak is made of logits-shaped tensors?
    # logits fp32 = 32*1024*32000*4 = 4.19 GB ; bf16 = 2.10 GB
    for label, nbytes in [("fp32 logits (4.19 GB)", 32 * 1024 * 32000 * 4),
                          ("bf16 logits (2.10 GB)", 32 * 1024 * 32000 * 2)]:
        n = sum(1 for b in at_peak if abs(b - nbytes) < nbytes * 0.02)
        if n:
            print(f"  {label}-sized blocks live at peak: {n}  "
                  f"({n * nbytes / GB:.2f} GB)")

    sizes = collections.Counter(e["size"] for e in tr if e["action"] == "alloc")
    big = sorted(sizes.items(), reverse=True)[:8]
    print(f"\nlargest alloc sizes over whole trace (MB, count): "
          f"{[(round(s / MB, 1), c) for s, c in big]}")
    total_big = sum(s * c for s, c in sizes.items() if s > 512 * MB)
    print(f"cumulative bytes allocated in >512MB chunks: {total_big / GB:.2f} GB "
          f"(churn, not simultaneous)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/prof/a2_baseline.pickle")
