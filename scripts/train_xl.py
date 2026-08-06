"""Train a GPT-2 XL-scale (~1.5B) TransformerLM on 8×A800 with FSDP2.

Grew out of a smaller DDP training script (not carried into this repo). It reuses
the same gpt2xl primitives (model, AdamW, cosine schedule, cross_entropy, batch
sampling) but replaces DDP with PyTorch-native FSDP2 and adds the machinery a
1.5B run needs: activation checkpointing, gradient accumulation, and sharded
checkpoint save/resume via torch.distributed.checkpoint.

Launch (8 GPUs, single node):
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 uv run torchrun --nproc_per_node=8 \
        --master_port=29540 scripts/train_xl.py --run-name xl-smoke \
        --train-data data/fineweb_train.bin \
        --val-data data/fineweb_valid.bin \
        --vocab-size 32000 --context-length 1024 \
        --d-model 1600 --num-layers 48 --num-heads 25 --d-ff 4288 \
        --tie-embeddings --micro-batch 4 --grad-accum-steps 8 \
        --max-iters 200 --lr 2e-4 --warmup-iters 50

Data files are flat uint16 .bin token streams (see scripts/encode_fineweb.py),
read memory-mapped so the 20GB corpus never enters RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

# model_xl is the FlashAttention build of the A1 model (see gpt2xl/model_xl.py).
from gpt2xl.model_xl import TransformerLM
from gpt2xl.nn_utils import cross_entropy, get_batch
from gpt2xl.optimizer import AdamW, get_lr_cosine_schedule


def ddp_setup() -> tuple[int, int, int]:
    """Init the NCCL process group under torchrun. Returns (rank, local_rank, world_size)."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


class CheckpointedBlock(torch.nn.Module):
    """Runs one TransformerBlock under activation checkpointing (recompute in
    backward instead of storing its internal activations)."""

    def __init__(self, block: torch.nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    p.add_argument("--out-dir", default="out/runs")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    # Model (defaults = GPT-2 XL scale)
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--context-length", type=int, default=1024)
    p.add_argument("--d-model", type=int, default=1600)
    p.add_argument("--d-ff", type=int, default=4288)
    p.add_argument("--num-layers", type=int, default=48)
    p.add_argument("--num-heads", type=int, default=25)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--tie-embeddings", action="store_true")
    # Optimization
    p.add_argument("--micro-batch", type=int, default=4, help="per-GPU per-microstep batch")
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-iters", type=int, default=38000, help="optimizer steps")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=None, help="default lr/10")
    p.add_argument("--warmup-iters", type=int, default=1000)
    p.add_argument("--cosine-iters", type=int, default=None, help="default max-iters")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # Runtime
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--checkpoint-interval", type=int, default=2000,
                   help="0 disables checkpointing entirely, including the final write. "
                        "Throughput measurement wants this: a large interval still hits "
                        "the end-of-run save, which for 1.5B is 18 GB per run.")
    p.add_argument("--max-runtime-minutes", type=float, default=None)
    p.add_argument("--resume", action="store_true", help="resume from checkpoint dir if present")
    p.add_argument("--no-activation-checkpoint", action="store_true",
                   help="disable per-block activation checkpointing (uses more memory, less recompute)")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile each transformer block (operator fusion)")
    p.add_argument("--compile-scope", default="block", choices=["block", "root"],
                   help="C3: 'block' compiles each TransformerBlock (default); 'root' compiles "
                        "the whole model once, after sharding — a larger graph, but FSDP2 "
                        "collectives and the checkpoint wrapper both land inside it")
    # --- optimization experiments (docs/实战-训练优化实验记录.md) ---------------- #
    # All are switches, never replacements, so the baseline stays reproducible and
    # A/B comparison needs no code edits.
    p.add_argument("--ac-every-n", type=int, default=1,
                   help="C1: checkpoint 1 of every N blocks (1 = every block, current default)")
    p.add_argument("--no-reshard-after-forward", action="store_true",
                   help="C5: keep params gathered after forward (trades memory for one less all-gather)")
    p.add_argument("--loss-impl", default="manual", choices=["manual", "fused"],
                   help="B3: 'manual' = repo cross_entropy, 'fused' = F.cross_entropy")
    p.add_argument("--no-logits-float", action="store_true",
                   help="B3b: skip the explicit logits.float() upcast (saves a full-size fp32 copy)")
    p.add_argument("--optim-impl", default="custom", choices=["custom", "fused", "foreach"],
                   help="B4: 'custom' = repo AdamW, else torch.optim.AdamW with that flag")
    p.add_argument("--prefetch", action="store_true",
                   help="B5: overlap batch H2D copy with compute via pinned buffers")
    p.add_argument("--profile-steps", type=int, default=0,
                   help="A1: if >0, capture a torch.profiler trace on rank 0 and exit")
    p.add_argument("--profile-out", default=None, help="A1: chrome trace output path")
    p.add_argument("--memory-snapshot", default=None,
                   help="A2: dump a CUDA memory snapshot for one step to this path, then exit")
    p.add_argument("--keep-checkpoints", type=int, default=1,
                   help="B2: how many step-tagged checkpoints to retain (1 = old overwrite behavior)")
    return p.parse_args()


def build_model(args, device) -> TransformerLM:
    """Build on CPU, wrap blocks for activation checkpointing, then FSDP2-shard
    each block + the root and move the shards to GPU. Each rank holds a full CPU
    copy briefly (1TB RAM is ample) but only a 1/world_size shard on the GPU."""
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        tie_embeddings=args.tie_embeddings,
    )
    # Optionally compile each raw block first (operator fusion), then wrap for
    # activation checkpointing, then shard. Compiling the clean block graph before
    # the checkpoint wrapper lets the recompute run the fused kernels too.
    if args.compile and args.compile_scope == "block":
        model.layers = torch.nn.ModuleList(torch.compile(b) for b in model.layers)
    # Wrap each block for activation checkpointing BEFORE sharding (unless disabled).
    # --ac-every-n K checkpoints only every K-th block: fewer recompute FLOPs but
    # more stored activations (experiment C1).
    if not args.no_activation_checkpoint:
        model.layers = torch.nn.ModuleList(
            CheckpointedBlock(b) if i % args.ac_every_n == 0 else b
            for i, b in enumerate(model.layers)
        )

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    # Shard each block into its own communication group (enables prefetch /
    # release-after-use), then shard the root (embeddings, final norm, head).
    reshard = not args.no_reshard_after_forward
    for blk in model.layers:
        fully_shard(blk, mp_policy=mp, reshard_after_forward=reshard)
    fully_shard(model, mp_policy=mp, reshard_after_forward=reshard)
    model = model.to(device)
    # C3: root scope compiles once over the sharded model instead of per block.
    # This must happen after fully_shard, so the collectives are part of the graph
    # Dynamo traces rather than opaque calls around 48 separate graphs.
    # torch.compile at the root returns an OptimizedModule, whose raw .state_dict()
    # prefixes every key with "_orig_mod.". That would break resume across scopes --
    # except this script saves through DCP's get_state_dict/set_state_dict, which
    # unwrap the compile wrapper and emit unprefixed keys. Verified: a compiled and
    # an uncompiled module produce identical key sets. So checkpoints ARE
    # interchangeable between block and root scope here. If this ever switches to a
    # raw model.state_dict(), the prefix comes back.
    if args.compile and args.compile_scope == "root":
        model = torch.compile(model)
    return model


def compute_loss(model, x, y, args):
    """Forward + loss under the implementation selected by --loss-impl / --no-logits-float.

    The 'manual' path reproduces the original: upcast logits to fp32, then the
    repo's hand-written cross_entropy. The 'fused' path calls F.cross_entropy,
    which accumulates in fp32 internally, so the explicit upcast is optional
    (--no-logits-float drops it, saving a full-size fp32 copy of the logits).
    """
    logits = model(x)
    if not args.no_logits_float:
        logits = logits.float()
    if args.loss_impl == "fused":
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
    return cross_entropy(logits, y)


def build_optimizer(model, args):
    """Repo AdamW by default; torch.optim.AdamW with fused/foreach for experiment B4."""
    common = dict(lr=args.lr, betas=(args.beta1, args.beta2),
                  eps=args.eps, weight_decay=args.weight_decay)
    if args.optim_impl == "custom":
        return AdamW(model.parameters(), **common)
    kw = {"fused": True} if args.optim_impl == "fused" else {"foreach": True}
    return torch.optim.AdamW(model.parameters(), **common, **kw)


class Prefetcher:
    """Overlaps the next batch's host-to-device copy with the current step's compute.

    get_batch() builds CPU tensors, which we copy into pinned staging buffers and
    issue as non_blocking transfers on a side stream. Without pinned memory a
    .to(device) call is synchronous, so the GPU idles for the whole copy.
    """

    def __init__(self, data, args, device):
        self.data, self.args, self.device = data, args, device
        self.stream = torch.cuda.Stream(device=device)
        shape = (args.micro_batch, args.context_length)
        self.pin_x = torch.empty(shape, dtype=torch.long).pin_memory()
        self.pin_y = torch.empty(shape, dtype=torch.long).pin_memory()
        self.next = None
        self._issue()

    def _issue(self) -> None:
        x, y = get_batch(self.data, self.args.micro_batch, self.args.context_length, "cpu")
        self.pin_x.copy_(x)
        self.pin_y.copy_(y)
        with torch.cuda.stream(self.stream):
            self.next = (self.pin_x.to(self.device, non_blocking=True),
                         self.pin_y.to(self.device, non_blocking=True))

    def get(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        x, y = self.next
        self._issue()
        return x, y


@torch.no_grad()
def evaluate(model, val_data, args, device) -> float:
    model.eval()
    rng = np.random.default_rng(1234)
    losses = []
    for _ in range(args.eval_batches):
        starts = rng.integers(0, len(val_data) - args.context_length, args.micro_batch)
        x = np.stack([val_data[i : i + args.context_length] for i in starts]).astype(np.int64)
        y = np.stack([val_data[i + 1 : i + 1 + args.context_length] for i in starts]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        logits = model(x).float()
        losses.append(cross_entropy(logits, y).item())
    model.train()
    return float(np.mean(losses))


def save_ckpt(ckpt_dir, model, optimizer, step, keep: int = 1) -> None:
    """Save a sharded checkpoint.

    keep == 1 reproduces the original behavior (one directory, overwritten every
    time). keep > 1 writes step-tagged siblings and prunes the oldest, so a crash
    mid-write cannot destroy the only copy (experiment B2).
    """
    if keep <= 1:
        target = ckpt_dir
    else:
        target = ckpt_dir.parent / f"{ckpt_dir.name}-{step:07d}"
    msd, osd = get_state_dict(model, optimizer)
    dcp.save({"model": msd, "optim": osd, "step": torch.tensor(step)}, checkpoint_id=str(target))
    if keep > 1 and (not dist.is_initialized() or dist.get_rank() == 0):
        saved = sorted(ckpt_dir.parent.glob(f"{ckpt_dir.name}-*"))
        for stale in saved[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)


def latest_ckpt(ckpt_dir: Path) -> Path | None:
    """Newest usable checkpoint: a step-tagged sibling if any, else the plain dir."""
    tagged = sorted(ckpt_dir.parent.glob(f"{ckpt_dir.name}-*"))
    if tagged:
        return tagged[-1]
    return ckpt_dir if ckpt_dir.exists() else None


def load_ckpt(ckpt_dir, model, optimizer) -> int:
    msd, osd = get_state_dict(model, optimizer)
    step_t = torch.tensor(0)
    state = {"model": msd, "optim": osd, "step": step_t}
    dcp.load(state, checkpoint_id=str(ckpt_dir))
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    return int(state["step"].item())


def run_measurement(model, optimizer, train_data, args, device, is_main, rank) -> None:
    """Experiments A1/A2: capture a profiler trace or a memory snapshot, then return.

    Warms up first so neither capture is polluted by graph capture / autotune /
    allocator growth. Only rank 0 records: eight concurrent profilers would perturb
    each other and produce eight huge traces.
    """
    warmup = 5

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum_steps):
            x, y = get_batch(train_data, args.micro_batch, args.context_length, device)
            loss = compute_loss(model, x, y, args) / args.grad_accum_steps
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    for _ in range(warmup):
        one_step()
    torch.cuda.synchronize(device)

    if args.memory_snapshot:
        # Reset so the snapshot shows one clean iteration, not the warmup ramp.
        torch.cuda.reset_peak_memory_stats(device)
        if rank == 0:
            torch.cuda.memory._record_memory_history(max_entries=1_000_000)
        one_step()
        torch.cuda.synchronize(device)
        if rank == 0:
            torch.cuda.memory._dump_snapshot(args.memory_snapshot)
            torch.cuda.memory._record_memory_history(enabled=None)
            print(f"[mem] snapshot -> {args.memory_snapshot}")
            print(f"[mem] peak_allocated {torch.cuda.max_memory_allocated(device)/1024**3:.2f} GB")
            print(f"[mem] peak_reserved  {torch.cuda.max_memory_reserved(device)/1024**3:.2f} GB")
        return

    # Profiler path. wait=1/warmup=2 lets the profiler itself settle before active.
    from torch.profiler import ProfilerActivity, profile, schedule
    if rank != 0:
        for _ in range(args.profile_steps + 3):
            one_step()
        return
    sched = schedule(wait=1, warmup=2, active=args.profile_steps, repeat=1)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=sched, record_shapes=False, with_stack=False, profile_memory=False,
    ) as prof:
        for _ in range(args.profile_steps + 3):
            one_step()
            prof.step()
    out = args.profile_out or "out/runs/profile_trace.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(out)
    print(f"[prof] trace -> {out}")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))


def main() -> None:
    args = parse_args()
    min_lr = args.min_lr if args.min_lr is not None else args.lr / 10
    cosine_iters = args.cosine_iters if args.cosine_iters is not None else args.max_iters

    rank, local_rank, world_size = ddp_setup()
    is_main = rank == 0
    device = f"cuda:{local_rank}"

    run_dir = Path(args.out_dir) / args.run_name
    ckpt_dir = run_dir / "ckpt"
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump({**vars(args), "world_size": world_size}, f, indent=2)
        log_file = open(run_dir / "log.jsonl", "a")
    else:
        log_file = None

    def log(record: dict) -> None:
        if log_file is not None:
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()

    # Distinct seed per rank so each GPU draws different microbatches; the
    # gradient reduce-scatter then averages across the global batch.
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.set_float32_matmul_precision("high")  # TF32 for the fp32 residual path

    # Flat uint16 token streams, memory-mapped (never loaded into RAM).
    train_data = np.memmap(args.train_data, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.val_data, dtype=np.uint16, mode="r")

    model = build_model(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    global_batch = args.micro_batch * args.grad_accum_steps * world_size
    if is_main:
        print(f"[{args.run_name}] {n_params / 1e9:.3f}B params, world_size={world_size}, "
              f"global_batch={global_batch} seqs ({global_batch * args.context_length:,} tok/step)")

    optimizer = build_optimizer(model, args)

    start_step = 0
    if args.resume:
        src = latest_ckpt(ckpt_dir)
        if src is not None:
            start_step = load_ckpt(src, model, optimizer)
            if is_main:
                print(f"[{args.run_name}] resumed from step {start_step} ({src.name})")

    # A1/A2: measurement-only modes. Both run a few steps and exit without
    # touching checkpoints, so they can never disturb a real run.
    if args.profile_steps or args.memory_snapshot:
        run_measurement(model, optimizer, train_data, args, device, is_main, rank)
        dist.destroy_process_group()
        return

    prefetcher = Prefetcher(train_data, args, device) if args.prefetch else None

    t_start = time.perf_counter()
    running_loss, running_count = 0.0, 0
    running_gnorm = 0.0
    best_val = float("inf")
    diverged = False

    for it in range(start_step + 1, args.max_iters + 1):
        lr = get_lr_cosine_schedule(it, args.lr, min_lr, args.warmup_iters, cosine_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(args.grad_accum_steps):
            if prefetcher is not None:
                x, y = prefetcher.get()
            else:
                x, y = get_batch(train_data, args.micro_batch, args.context_length, device)
            loss = compute_loss(model, x, y, args) / args.grad_accum_steps
            loss.backward()
            step_loss += loss.item()
        # DTensor-aware global grad norm clip (reduces across shards) — the repo's
        # nn_utils.gradient_clipping would only see the local shard and under-clip.
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running_loss += step_loss
        running_count += 1
        # Leading indicator of loss spikes / divergence: it is already computed by
        # the clip above, so logging it is free. Under FSDP2 it comes back as a
        # DTensor, which needs a full_tensor() before .item().
        if hasattr(gnorm, "full_tensor"):
            gnorm = gnorm.full_tensor()
        running_gnorm += float(gnorm)

        if it % args.log_interval == 0:
            wall = time.perf_counter() - t_start
            train_loss = running_loss / running_count
            grad_norm = running_gnorm / running_count
            running_loss, running_count, running_gnorm = 0.0, 0, 0.0
            steps_done = it - start_step
            # NOTE: tok_per_s is a CUMULATIVE average from start_step. It underestimates
            # configs with warmup cost (torch.compile graph capture). For experiments use
            # the instantaneous rate between two log records — see scripts/measure_throughput.py.
            tok_per_s = steps_done * global_batch * args.context_length / wall
            log({"type": "train", "step": it, "wall": round(wall, 1),
                 "loss": round(train_loss, 4), "lr": lr, "tok_per_s": round(tok_per_s),
                 "grad_norm": round(grad_norm, 4),
                 "max_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 2)})
            bad = not math.isfinite(train_loss) or train_loss > 20
            out_of_time = bool(args.max_runtime_minutes) and wall > args.max_runtime_minutes * 60
            flags = torch.tensor([1.0 if bad else 0.0, 1.0 if out_of_time else 0.0], device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            bad, out_of_time = flags[0].item() > 0, flags[1].item() > 0
            if bad:
                if is_main:
                    print(f"[{args.run_name}] DIVERGED at step {it} (loss={train_loss:.2f})")
                    log({"type": "diverged", "step": it, "loss": train_loss})
                diverged = True
                break
            if out_of_time:
                if is_main:
                    print(f"[{args.run_name}] hit max runtime at step {it}")
                break

        if it % args.eval_interval == 0 or it == args.max_iters:
            val_loss = evaluate(model, val_data, args, device)
            if is_main:
                wall = time.perf_counter() - t_start
                best_val = min(best_val, val_loss)
                print(f"[{args.run_name}] step {it}/{args.max_iters} wall {wall:.0f}s val_loss {val_loss:.4f}")
                log({"type": "eval", "step": it, "wall": round(wall, 1), "val_loss": round(val_loss, 4)})

        if args.checkpoint_interval > 0 and (
                it % args.checkpoint_interval == 0 or it == args.max_iters):
            save_ckpt(ckpt_dir, model, optimizer, it, args.keep_checkpoints)  # collective
            if is_main:
                log({"type": "checkpoint", "step": it})

    if not diverged and args.checkpoint_interval > 0:
        save_ckpt(ckpt_dir, model, optimizer, it, args.keep_checkpoints)
    if is_main:
        log({"type": "final", "step": it, "best_val": best_val if best_val < float("inf") else None})
        print(f"[{args.run_name}] done, best val_loss {best_val:.4f}")
        if log_file is not None:
            log_file.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
