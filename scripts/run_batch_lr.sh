#!/usr/bin/env bash
# E1: does a larger global batch buy anything, once lr is retuned for it?
#
# C2 measured batch purely as a throughput knob (+3.6% / +5.8%) and rejected it
# because changing global batch changes convergence, so the two effects could not
# be ranked in one table. This runs the other half: batch AND lr together, scored
# on the only metric that unifies them -- val loss reached per unit wall-clock.
#
# EQUAL TOKEN BUDGET, not equal steps. Each config sees 524,288,000 training
# tokens, so a bigger batch means proportionally fewer optimizer steps. Equal
# steps would hand mb64 twice the baseline's compute and guarantee it "wins".
#
# Pre-registered criteria (written before any data was seen):
#   PRIMARY   val loss at the final (equal-token) eval point, vs baseline
#   SECONDARY wall-clock to reach the baseline's final val loss
#   STABILITY no loss spike; grad norm must not trend upward
#   REJECT    val loss worse than baseline by > 0.05  -> that lr rule fails here
#   NULL      all four within +/-0.02 -> 262K tok is already at/above the
#             critical batch size, C2's original rejection stands, and that is
#             a real result rather than a failed experiment
#
# Known limit, stated up front: a 2000-step cosine schedule is not a 114,000-step
# cosine schedule. This can say "does not diverge, early convergence is
# comparable/better"; it cannot say which config wins after 114,000 steps. The
# two directions have asymmetric strength -- a null result here transfers, a win
# here only earns a place in the long run, not a verified one.
set -euo pipefail

cd "$(dirname "$0")/.."

TOKENS=524288000          # equal token budget for every config
EVAL_POINTS=16            # val loss samples per run, aligned on token fraction
GPUS=0,1,2,3,4,5,6,7
PORT=29590
OUT=out/runs/batch_lr_results.tsv

# Adopted config from the A/B/C round: fused loss, fused AdamW, root-scope compile.
COMMON=(
  --train-data data/fineweb_train.bin
  --val-data data/fineweb_valid.bin
  --vocab-size 32000 --context-length 1024
  --d-model 1600 --num-layers 48 --num-heads 25 --d-ff 4288 --tie-embeddings
  --grad-accum-steps 1
  --min-lr 2e-5
  --compile --compile-scope root
  --loss-impl fused --optim-impl fused
  --eval-batches 32
  --checkpoint-interval 0     # 0, not "large": a large interval still trips the
)                             # end-of-run save, which cost 780 GB last round.

if [ ! -f "$OUT" ]; then
  printf 'label\tmb\tglobal_tok\tlr\tsteps\tstatus\tfinal_val\twall_s\ttok_per_s\n' > "$OUT"
fi

run_one() {
  local label=$1
  local mb=$2
  local lr=$3

  local per_step=$(( mb * 1024 * 8 ))
  local steps=$(( TOKENS / per_step ))
  local warmup=$(( steps / 20 ))              # 5% of the run, same shape for all
  local eval_int=$(( steps / EVAL_POINTS ))
  local name="e1-${label}"
  local dir="out/runs/${name}"

  echo "=== ${label}: mb=${mb} lr=${lr} -> ${steps} steps x ${per_step} tok ==="
  rm -rf "$dir"

  local rc=0
  CUDA_VISIBLE_DEVICES=$GPUS uv run torchrun --nproc_per_node=8 \
    --master_port=$PORT scripts/train_xl.py --run-name "$name" \
    "${COMMON[@]}" \
    --micro-batch "$mb" --lr "$lr" \
    --max-iters "$steps" --cosine-iters "$steps" --warmup-iters "$warmup" \
    --eval-interval "$eval_int" \
    > "out/runs/${name}.log" 2>&1 || rc=$?

  local status final wall tps
  if [ $rc -ne 0 ]; then
    if grep -qi "out of memory" "out/runs/${name}.log"; then status=OOM; else status="FAIL_rc${rc}"; fi
    final=-; wall=-; tps=-
    echo "  ${status} -- last lines:"; tail -3 "out/runs/${name}.log"
  else
    # Last eval record is the equal-token comparison point.
    final=$(grep '"type": "eval"' "$dir/log.jsonl" | tail -1 | python3 -c \
      'import json,sys; print(json.loads(sys.stdin.read())["val_loss"])' 2>/dev/null || echo -)
    wall=$(grep '"type": "eval"' "$dir/log.jsonl" | tail -1 | python3 -c \
      'import json,sys; print(json.loads(sys.stdin.read())["wall"])' 2>/dev/null || echo -)
    tps=$(grep '"type": "train"' "$dir/log.jsonl" | tail -1 | python3 -c \
      'import json,sys; print(json.loads(sys.stdin.read()).get("tok_per_s","-"))' 2>/dev/null || echo -)
    status=ok
    echo "  ok  final_val=${final}  wall=${wall}s"
  fi

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$mb" "$per_step" "$lr" "$steps" "$status" "$final" "$wall" "$tps" >> "$OUT"
}

# baseline           current config, the comparison point
# sqrt15 / sqrt2     the "batch x2 -> lr x sqrt(2)" folk rule at two batch sizes
# linear             same batch as sqrt2 but linear lr scaling; this PAIR is the
#                    most informative part -- the two rules differ by 1.41x here,
#                    which is well outside noise, so it can actually discriminate
run_one baseline 32 2e-4
run_one sqrt15   48 2.45e-4
run_one sqrt2    64 2.83e-4
run_one linear   64 4e-4

echo
echo "=== E1 DONE ==="
column -t "$OUT"
