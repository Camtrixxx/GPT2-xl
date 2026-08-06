"""Export the FSDP2/DCP sharded xl-full checkpoint into a single checkpoint.pt.

scripts/train_xl.py saves with torch.distributed.checkpoint (one shard per rank),
but scripts/generate.py expects the A1 single-file format {"model": state_dict}.
This reads the sharded checkpoint offline (no distributed init, full tensors are
reassembled on CPU) and strips the wrapper prefixes that FSDP/activation
checkpointing/torch.compile added to the parameter names:

  layers.<i>.block.<rest>            -> layers.<i>.<rest>      (CheckpointedBlock)
  layers.<i>.block._orig_mod.<rest>  -> layers.<i>.<rest>      (torch.compile)

Usage:
    uv run python scripts/export_xl_checkpoint.py --run-dir out/runs/xl-full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict


def strip_wrappers(key: str) -> str:
    """Remove CheckpointedBlock / torch.compile prefixes from a parameter name."""
    key = key.replace("._orig_mod.", ".")
    parts = key.split(".")
    # drop a "block" segment that sits right after layers.<idx>
    if len(parts) > 2 and parts[0] == "layers" and parts[2] == "block":
        parts.pop(2)
    return ".".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", default=None, help="default <run-dir>/checkpoint.pt")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "ckpt"
    out_path = Path(args.out) if args.out else run_dir / "checkpoint.pt"

    # no_dist=True + empty planner: read every shard and rebuild full tensors on CPU.
    state: dict = {}
    _load_state_dict(
        state,
        storage_reader=dcp.FileSystemReader(str(ckpt_dir)),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )

    step = int(state["step"].item()) if "step" in state else -1
    model_sd = {strip_wrappers(k): v for k, v in state["model"].items()}
    print(f"loaded step {step}, {len(model_sd)} model tensors")
    print("sample keys:", list(model_sd)[:3], "...", list(model_sd)[-2:])

    torch.save({"model": model_sd, "step": step}, out_path)
    size_gb = out_path.stat().st_size / 1e9
    print(f"wrote {out_path} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
