"""Do block-scope and root-scope checkpoints actually restore the same WEIGHTS?

Why this exists even though check_compile_scope_ckpt.sh already says PASS:
that script's verdict is "loss did not jump back toward ln(32000)". On a tiny
model 10 steps in, loss is ~10.30 while a fresh init is ~10.37 -- the two are
nearly indistinguishable, so a resume that silently loaded NOTHING would also
pass. Its real evidence is the "resumed from step" line, and that only proves
DCP read back the step counter, which is one small tensor saved next to the
model rather than part of it. Neither observation touches the actual parameters.

So this checks the thing the claim is about: write a checkpoint under one
compile scope, load it under the other, and compare parameter tensors
elementwise against the values that were saved. A prefix mismatch would leave
the loaded model at its random init, which shows up here as a large max|delta|
rather than as an exact zero.

The pass condition is EXACT equality (max|delta| == 0), not a tolerance. This is
a serialization round trip, not a numerical computation -- bf16 shards written
and read back should be bit-identical, so any nonzero delta means something was
substituted rather than restored.

Run: CUDA_VISIBLE_DEVICES=6,7 uv run torchrun --nproc_per_node=2 \
       --master_port=29573 scripts/check_scope_ckpt_weights.py
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint

from gpt2xl.model_xl import TransformerLM
from gpt2xl.optimizer import AdamW

TINY = dict(vocab_size=32000, context_length=256, d_model=256, num_layers=4,
            num_heads=4, d_ff=688, rope_theta=10000.0, tie_embeddings=True)


class CheckpointedBlock(torch.nn.Module):
    """Mirrors train_xl.py: activation checkpointing sits between compile and FSDP."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False)


def build(scope: str, device, seed: int):
    """Rebuild the exact wrapping order train_xl.py uses, for a given scope."""
    torch.manual_seed(seed)
    model = TransformerLM(**TINY)
    if scope == "block":
        model.layers = torch.nn.ModuleList(torch.compile(b) for b in model.layers)
    model.layers = torch.nn.ModuleList(CheckpointedBlock(b) for b in model.layers)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for blk in model.layers:
        fully_shard(blk, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model = model.to(device)
    if scope == "root":
        model = torch.compile(model)
    opt = AdamW(model.parameters(), lr=1e-4)
    return model, opt


def local_params(model, opt) -> dict[str, torch.Tensor]:
    """Flat name -> local shard, via the same API train_xl.py saves through."""
    msd, _ = get_state_dict(model, opt)
    out = {}
    for k, v in msd.items():
        t = v.to_local() if hasattr(v, "to_local") else v
        out[k] = t.detach().float().cpu().clone()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", default="out/runs/_scope_ckpt_probe")
    args = p.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    is_main = rank == 0
    ckpt = Path(args.ckpt_dir)

    def log(msg):
        if is_main:
            print(msg, flush=True)

    log("=== cross-scope checkpoint WEIGHT equality (2 GPU, tiny model) ===")
    log("pass condition: max|delta| == 0 exactly (a serialization round trip)")

    for src, dst in [("block", "root"), ("root", "block")]:
        if is_main and ckpt.exists():
            shutil.rmtree(ckpt, ignore_errors=True)
        dist.barrier()

        # Save under the source scope, after one step so params differ from init.
        model, opt = build(src, device, seed=1234)
        x = torch.randint(0, TINY["vocab_size"], (2, TINY["context_length"]), device=device)
        loss = model(x).float().sum()
        loss.backward()
        opt.step()
        saved = local_params(model, opt)
        msd, osd = get_state_dict(model, opt)
        dcp.save({"model": msd, "optim": osd, "step": torch.tensor(7)},
                 checkpoint_id=str(ckpt))
        del model, opt
        torch.cuda.empty_cache()
        dist.barrier()

        # Load under the destination scope, from a DIFFERENT random init, so a
        # failed load leaves visibly wrong values rather than coincidentally
        # matching ones.
        model2, opt2 = build(dst, device, seed=999)
        before = local_params(model2, opt2)
        msd2, osd2 = get_state_dict(model2, opt2)
        state = {"model": msd2, "optim": osd2, "step": torch.tensor(0)}
        dcp.load(state, checkpoint_id=str(ckpt))
        set_state_dict(model2, opt2, model_state_dict=state["model"],
                       optim_state_dict=state["optim"])
        after = local_params(model2, opt2)

        missing = sorted(set(saved) - set(after))
        extra = sorted(set(after) - set(saved))
        worst, worst_key = 0.0, None
        for k in sorted(set(saved) & set(after)):
            d = (saved[k] - after[k]).abs().max().item()
            if d > worst:
                worst, worst_key = d, k
        # Sanity: the load must have CHANGED something, or we are comparing a
        # model to itself and the zero delta would be meaningless.
        moved = max((before[k] - after[k]).abs().max().item()
                    for k in set(before) & set(after))

        step_back = int(state["step"].item())
        ok = (not missing and not extra and worst == 0.0 and moved > 0
              and step_back == 7)
        log(f"\n{'PASS' if ok else 'FAIL'}  {src} -> {dst}")
        log(f"   keys: {len(saved)} saved, {len(missing)} missing, {len(extra)} unexpected")
        log(f"   max|saved - loaded| = {worst:.3e}" + (f"  (worst: {worst_key})" if worst else ""))
        log(f"   load moved params by = {moved:.3e}  (must be > 0, else no-op compare)")
        log(f"   step restored = {step_back} (expected 7)")

    if is_main:
        shutil.rmtree(ckpt, ignore_errors=True)
    log("\n=== SCOPE WEIGHT CHECK DONE ===")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
