"""Experiment A3: measure instantaneous throughput for one train_xl.py config.

train_xl.py's own tok_per_s field is a CUMULATIVE average from step 0, which
systematically underestimates any config that pays a warmup cost — torch.compile
graph capture, cudnn autotune, allocator growth. The last sweep lost 22% that way
and nearly misjudged torch.compile as a regression.

This harness instead runs 60 steps, discards the first 20, and computes the rate
from the wall-clock difference between two late log records:

    tok/s = (step_b - step_a) * micro_batch * grad_accum * ctx * world_size
            / (wall_b - wall_a)

Each config runs 3 times and reports the median plus the spread; a spread above
~3% means something else was on the machine and the run should be repeated.

Usage:
    uv run python scripts/measure_throughput.py --label baseline
    uv run python scripts/measure_throughput.py --label c1_k2 --extra "--ac-every-n 2"
    uv run python scripts/measure_throughput.py --label b3a --extra "--loss-impl fused"
"""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

# Appended to, never rewritten: one line per measurement. This is the same file
# whose finished copy is archived at results/experiments/exp_results.tsv — the
# archive is committed, this working copy is not.
RESULTS = Path("out/runs/exp_results.tsv")

COMMON = [
    "--train-data", "data/fineweb_train.bin",
    "--val-data", "data/fineweb_valid.bin",
    "--vocab-size", "32000", "--context-length", "1024",
    "--d-model", "1600", "--num-layers", "48", "--num-heads", "25",
    "--d-ff", "4288", "--tie-embeddings",
    "--lr", "2e-4", "--warmup-iters", "50",
    # Keep eval/checkpoint out of the timed window entirely.
    # checkpoint-interval must be 0, not just large: a large interval still trips
    # train_xl.py's end-of-run save, which cost 18 GB per run x 45 runs = 780 GB
    # before this was noticed. The throughput numbers were unaffected (the write
    # lands after the step-20->60 window) but the disk was not.
    "--eval-interval", "100000", "--checkpoint-interval", "0",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True, help="experiment id, e.g. baseline / c1_k2")
    p.add_argument("--extra", default="", help="extra train_xl.py flags, quoted")
    p.add_argument("--micro-batch", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--context-length", type=int, default=1024)
    p.add_argument("--compile", default="1", help="1 = pass --compile (default), 0 = omit")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--discard", type=int, default=20, help="steps to skip before timing")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--port", default="29551")
    p.add_argument("--log-interval", type=int, default=10)
    return p.parse_args()


def one_rep(args, rep: int) -> dict:
    """Run one training job and return its instantaneous rate, or an error dict."""
    run = f"exp-{args.label}-r{rep}"
    run_dir = Path("out/runs") / run
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    log_path = Path("out/runs") / f"{run}.log"

    cmd = [
        "uv", "run", "torchrun", f"--nproc_per_node={args.nproc}",
        f"--master_port={args.port}", "scripts/train_xl.py", "--run-name", run,
        *COMMON,
        "--micro-batch", str(args.micro_batch),
        "--grad-accum-steps", str(args.grad_accum_steps),
        "--max-iters", str(args.steps),
        "--log-interval", str(args.log_interval),
    ]
    # context_length is in COMMON; override it if the caller changed it (experiment C4).
    if args.context_length != 1024:
        ci = cmd.index("--context-length")
        cmd[ci + 1] = str(args.context_length)
    if args.compile == "1":
        cmd.append("--compile")
    cmd += shlex.split(args.extra)

    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)

    if proc.returncode != 0:
        text = log_path.read_text(errors="replace")
        low = text.lower()
        status = "OOM" if ("out of memory" in low or "outofmemory" in low) else f"FAIL_rc{proc.returncode}"
        tail = "\n".join(text.strip().splitlines()[-3:])
        return {"status": status, "detail": tail}

    records = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text().splitlines()
        if '"type": "train"' in line
    ]
    late = [r for r in records if r["step"] > args.discard]
    if len(late) < 2:
        return {"status": "TOO_FEW_RECORDS"}

    a, b = late[0], late[-1]
    tok = ((b["step"] - a["step"]) * args.micro_batch * args.grad_accum_steps
           * args.context_length * args.nproc)
    dt = b["wall"] - a["wall"]
    return {
        "status": "ok",
        "tok_per_s": tok / dt,
        "window": f'{a["step"]}->{b["step"]}',
        "max_mem_gb": max(r.get("max_mem_gb", 0) for r in late),
        "loss_last": b["loss"],
        "grad_norm_last": b.get("grad_norm"),
    }


def config_note(args) -> str:
    """Everything that distinguishes this run, not just --extra.

    Without this, a row for micro_batch=48 is byte-identical to the mb=32 row
    whenever both pass the same --extra flags, which makes the results file
    silently ambiguous when read back weeks later.
    """
    parts = []
    if args.micro_batch != 32:
        parts.append(f"mb={args.micro_batch}")
    if args.grad_accum_steps != 1:
        parts.append(f"accum={args.grad_accum_steps}")
    if args.context_length != 1024:
        parts.append(f"ctx={args.context_length}")
    if args.compile != "1":
        parts.append("no-compile")
    if args.extra:
        parts.append(args.extra)
    return " ".join(parts)


def main() -> None:
    args = parse_args()
    print(f"=== {args.label} === mb={args.micro_batch} accum={args.grad_accum_steps} "
          f"ctx={args.context_length} compile={args.compile} extra={args.extra!r}")

    reps = []
    for r in range(1, args.reps + 1):
        res = one_rep(args, r)
        if res["status"] != "ok":
            print(f"  rep{r}: {res['status']}  {res.get('detail','')}")
            # A hard failure (OOM) is a property of the config, not noise: stop early.
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            with open(RESULTS, "a") as f:
                f.write(f"{args.label}\t{res['status']}\t-\t-\t-\t-\t{config_note(args)}\n")
            sys.exit(0)
        reps.append(res)
        print(f"  rep{r}: {res['tok_per_s']:>10,.0f} tok/s   "
              f"max_mem {res['max_mem_gb']:.2f} GB   window {res['window']}   "
              f"loss {res['loss_last']:.4f}")

    rates = [r["tok_per_s"] for r in reps]
    med = statistics.median(rates)
    spread = (max(rates) - min(rates)) / med * 100
    mem = max(r["max_mem_gb"] for r in reps)
    # MFU on the 6ND convention; N = 1.5308e9 params, 8x A800 BF16 peak = 2496 TFLOP/s.
    mfu = 6 * 1.5308e9 * med / 2496e12 * 100

    print(f"  median {med:,.0f} tok/s   spread {spread:.1f}%   "
          f"max_mem {mem:.2f} GB   MFU(6ND) {mfu:.2f}%")
    if spread > 3:
        print("  WARNING: spread >3% — check for other load on the machine")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(f"{args.label}\tok\t{med:.0f}\t{spread:.1f}\t{mem:.2f}\t{mfu:.2f}\t{config_note(args)}\n")


if __name__ == "__main__":
    main()
