#!/usr/bin/env bash
# Stage C, part 2: batch shape and compile scope.
#
# C2 rescans micro_batch. The original scan picked 32 when the loss path was
# holding ~16 GB of fp32 logits; B3a freed 4.89 GB of that, so the largest batch
# that fits has moved and the old choice is no longer the right one by default.
# Note the token count per step changes with micro_batch, which is exactly why
# measure_throughput.py takes --micro-batch rather than inferring it.
#
# C4 (ctx 2048) is measured but NOT a candidate for the D/N=20 run: changing
# context length changes the model's task, so its throughput is not comparable
# to the ctx=1024 rows. It answers a different question — how the attention
# term scales — and is recorded as such.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

BASE="--loss-impl fused"

# C2: micro_batch sweep at the new memory baseline.
for mb in 48 64; do
  echo "### c2_mb$mb"
  uv run python scripts/measure_throughput.py --label "c2_mb$mb" \
    --micro-batch "$mb" --extra "$BASE" 2>&1 | tail -6
done

# C4: context length 2048 at half the micro-batch, so tokens/step stays constant
# and the comparison isolates attention cost from batch-size effects.
echo "### c4_ctx2048"
uv run python scripts/measure_throughput.py --label c4_ctx2048 \
  --context-length 2048 --micro-batch 16 --extra "$BASE" 2>&1 | tail -6

echo "=== C2/C4 done ==="
