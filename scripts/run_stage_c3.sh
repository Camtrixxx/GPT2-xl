#!/usr/bin/env bash
# Stage C, part 3: compile scope (C3).
#
# Smoke the new --compile-scope root switch on a tiny 2-GPU model first. Root-scope
# compile traces the sharded model, so it is the switch most likely to hit a Dynamo
# graph break or an FSDP2 interaction error — worth 30 seconds to find out before
# spending 8-GPU minutes.
set -u
cd "$(dirname "$0")/.."

TINY="--vocab-size 32000 --context-length 256 --d-model 256 --num-layers 4 \
  --num-heads 4 --d-ff 688 --tie-embeddings \
  --train-data data/fineweb_train.bin --val-data data/fineweb_valid.bin \
  --micro-batch 2 --grad-accum-steps 1 --max-iters 6 --log-interval 3 \
  --lr 1e-4 --warmup-iters 2 --eval-interval 1000 --checkpoint-interval 1000"

rm -rf out/runs/smoke-c3-root
CUDA_VISIBLE_DEVICES=6,7 uv run torchrun --nproc_per_node=2 --master_port=29563 \
  scripts/train_xl.py --run-name smoke-c3-root $TINY \
  --compile --compile-scope root > out/runs/smoke-c3-root.log 2>&1
if [ $? -ne 0 ]; then
  echo "SMOKE FAIL: --compile-scope root errored; skipping C3 measurement"
  grep -iE "error|exception" out/runs/smoke-c3-root.log | grep -v Warning | head -5
  echo "=== C3 done (skipped) ==="
  exit 0
fi
echo "SMOKE PASS: --compile-scope root"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "### c3_root"
uv run python scripts/measure_throughput.py --label c3_root \
  --extra "--loss-impl fused --compile-scope root" 2>&1 | tail -6

# C3 also asks what compile buys at all on the current baseline. The last
# measurement of that predates the fused loss, so re-measure the no-compile case.
echo "### c3_nocompile"
uv run python scripts/measure_throughput.py --label c3_nocompile \
  --compile 0 --extra "--loss-impl fused" 2>&1 | tail -6

echo "=== C3 done ==="
