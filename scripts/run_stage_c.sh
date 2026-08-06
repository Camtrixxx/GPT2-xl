#!/usr/bin/env bash
# Stage C driver: recompute/memory trade-offs, measured on top of the B3a baseline.
#
# B3a (fused cross_entropy, logits still upcast to fp32) passed the equivalence
# gate and freed 4.89 GB, so every stage-C config carries it. Measuring C1 on the
# old baseline would characterise a configuration we no longer intend to ship.
#
# C1 scans activation-checkpoint granularity; C5 tests whether keeping the
# unsharded params after forward buys anything. A1 already measured only 0.12%
# exposed communication, so C5 is expected to be small — it runs as a
# cross-check of that measurement, not in hope of a win.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

BASE="--loss-impl fused"

run() {  # label, extra flags
  echo "### $1"
  uv run python scripts/measure_throughput.py --label "$1" --extra "$2" 2>&1 | tail -6
}

# C1: how coarse can recompute get before memory, not time, becomes the limit?
run c1_k1_fusedloss "$BASE"                                # every block (= B3a)
run c1_k2           "$BASE --ac-every-n 2"                 # half the blocks
run c1_k4           "$BASE --ac-every-n 4"                 # quarter
run c1_off          "$BASE --no-activation-checkpoint"     # none (may OOM: that is the answer)

# C5: reshard_after_forward=False trades memory for one less all-gather.
run c5_noreshard    "$BASE --no-reshard-after-forward"

echo "=== C1/C5 done ==="
