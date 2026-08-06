#!/usr/bin/env bash
# Does a checkpoint written under --compile-scope block actually load under
# --compile-scope root (and vice versa)?
#
# Why this exists: I had documented that root scope breaks resume, because
# torch.compile returns an OptimizedModule whose state_dict keys carry an
# "_orig_mod." prefix. A key-set comparison on a plain nn.Sequential said DCP's
# get_state_dict strips it -- but that test had no FSDP, no activation
# checkpointing, and no real save/load round trip. Those are exactly the parts
# that could reintroduce the problem, so the claim in the docs was resting on a
# test that did not cover the path it was making claims about.
#
# This runs the real path on 2 GPUs with a tiny model: train N steps under one
# scope, then resume under the other and check the step counter came back and
# the loss continues rather than restarting near ln(32000)=10.37.
#
# The failure mode being hunted is SILENT: a resume that loads nothing still
# "works", it just quietly trains from scratch. So a non-zero exit code is not
# the signal -- the recovered step number and the loss level are.
set -u
cd "$(dirname "$0")/.."

TINY="--vocab-size 32000 --context-length 256 --d-model 256 --num-layers 4 \
  --num-heads 4 --d-ff 688 --tie-embeddings \
  --train-data data/fineweb_train.bin --val-data data/fineweb_valid.bin \
  --micro-batch 2 --grad-accum-steps 1 --log-interval 2 \
  --lr 1e-4 --warmup-iters 2 --eval-interval 1000"

run() {  # run <run-name> <scope> <max-iters> <extra...>
  local name=$1 scope=$2 iters=$3; shift 3
  CUDA_VISIBLE_DEVICES=6,7 uv run torchrun --nproc_per_node=2 --master_port=29571 \
    scripts/train_xl.py --run-name "$name" $TINY \
    --compile --compile-scope "$scope" --max-iters "$iters" \
    --checkpoint-interval "$iters" "$@" > "out/runs/$name.log" 2>&1
  return $?
}

# last logged train loss, and the step it belongs to
last_loss() { grep -o '"loss": [0-9.]*' "out/runs/$1/log.jsonl" | tail -1 | grep -o '[0-9.]*'; }
last_step() { grep -o '"step": [0-9]*' "out/runs/$1/log.jsonl" | tail -1 | grep -o '[0-9]*'; }

check() {  # check <from-scope> <to-scope>
  # Declared separately on purpose: bash expands every word of a `local`
  # statement before performing any of its assignments, so referring to $from
  # inside the same statement that assigns it yields an unset variable.
  local from=$1
  local to=$2
  local name="ckpt-scope-$from-to-$to"
  rm -rf "out/runs/$name" "out/runs/$name"-* "out/runs/$name.log" 2>/dev/null

  run "$name" "$from" 10 || { echo "FAIL  $from->$to  (initial run rc=$?)"; return 1; }
  local l1 s1; l1=$(last_loss "$name"); s1=$(last_step "$name")

  # Resume under the OTHER scope for 10 more steps.
  run "$name" "$to" 20 --resume || { echo "FAIL  $from->$to  (resume rc=$?)"; return 1; }
  local resumed l2 s2
  resumed=$(grep -o 'resumed from step [0-9]*' "out/runs/$name.log" | tail -1 | grep -o '[0-9]*$')
  l2=$(last_loss "$name"); s2=$(last_step "$name")

  if [ -z "${resumed:-}" ]; then
    echo "FAIL  $from -> $to : no 'resumed from step' line -- checkpoint not found"
    return 1
  fi
  # The real test: loss must continue from where it was, not restart at ~10.37.
  # A silent key mismatch gives a fresh model, so l2 would jump back up.
  local verdict="PASS"
  awk -v a="$l1" -v b="$l2" 'BEGIN{exit !(b < a + 0.5)}' || verdict="FAIL(loss jumped)"
  echo "$verdict  $from -> $to : resumed@$resumed  loss ${l1}(step $s1) -> ${l2}(step $s2)"
}

echo "=== cross-scope checkpoint interchange (2 GPU, tiny model) ==="
echo "reference: a fresh model starts near ln(32000) = 10.37"
check block root
check root block
check block block   # control: same-scope resume must obviously work
echo "=== CKPT SCOPE CHECK DONE ==="
