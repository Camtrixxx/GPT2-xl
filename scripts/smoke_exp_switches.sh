#!/usr/bin/env bash
# Fast validation of the experiment switches added to train_xl.py.
# Uses a tiny model on 2 GPUs so each case takes seconds: the point is to catch
# API/DTensor errors (does fused AdamW even accept DTensor params?) before
# spending 8-GPU time on the real sweep.
set -u

TINY="--vocab-size 32000 --context-length 256 --d-model 256 --num-layers 4 \
  --num-heads 4 --d-ff 688 --tie-embeddings \
  --train-data data/fineweb_train.bin --val-data data/fineweb_valid.bin \
  --micro-batch 2 --grad-accum-steps 1 --max-iters 6 --log-interval 3 \
  --lr 1e-4 --warmup-iters 2 --eval-interval 1000 --checkpoint-interval 1000"

CASES=(
  "base:"
  "ac_every_2:--ac-every-n 2"
  "ac_off:--no-activation-checkpoint"
  "no_reshard:--no-reshard-after-forward"
  "loss_fused:--loss-impl fused"
  "loss_fused_nofloat:--loss-impl fused --no-logits-float"
  "optim_foreach:--optim-impl foreach"
  "optim_fused:--optim-impl fused"
  "prefetch:--prefetch"
  "keep3:--keep-checkpoints 3 --checkpoint-interval 3"
)

PASS=0; FAIL=0
for case in "${CASES[@]}"; do
  NAME="${case%%:*}"; FLAGS="${case#*:}"
  RUN="smoke-sw-$NAME"
  rm -rf "out/runs/$RUN" "out/runs/$RUN"-* 2>/dev/null
  LOG="out/runs/$RUN.log"
  CUDA_VISIBLE_DEVICES=6,7 uv run torchrun --nproc_per_node=2 --master_port=29561 \
    scripts/train_xl.py --run-name "$RUN" $TINY $FLAGS > "$LOG" 2>&1
  RC=$?
  if [ $RC -eq 0 ]; then
    GN=$(grep -o '"grad_norm": [0-9.]*' "out/runs/$RUN/log.jsonl" 2>/dev/null | tail -1)
    LOSS=$(grep -o '"loss": [0-9.]*' "out/runs/$RUN/log.jsonl" 2>/dev/null | tail -1)
    echo "PASS  $NAME  ($LOSS, $GN)"
    PASS=$((PASS+1))
  else
    echo "FAIL  $NAME  rc=$RC"
    grep -iE "error|Error|Exception" "$LOG" | grep -v Warning | head -2 | sed 's/^/        /'
    FAIL=$((FAIL+1))
  fi
done
echo "=== switches: $PASS pass, $FAIL fail ==="
