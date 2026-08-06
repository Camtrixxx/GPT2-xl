"""Follow-up gate for B3b: does bf16 logits into the loss actually hurt convergence?

B3b (F.cross_entropy on bf16 logits, no explicit .float()) measured 13.22 GB peak
vs the baseline's 23.97 GB — a 10.75 GB saving, more than twice what B3a gives.
That is too large to discard on the strength of the equivalence gate alone, because
the equivalence gate was asking the wrong question of it: B3b deliberately changes
the numerical path, so a single-step delta of -3.51e-03 is expected, not damning.

The right question for a deliberate precision change is the same one B4 gets:
does the trajectory agree over enough steps? So this reuses the B4 standard.

One caveat this cannot settle: 200 steps of a 4-layer model says nothing about
whether bf16 logits cause late-training instability at 1.5B over 38k+ steps. A pass
here licenses a longer trial, not a production decision.

Usage:
    CUDA_VISIBLE_DEVICES=7 uv run python scripts/check_b3b_convergence.py
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from gpt2xl.model_xl import TransformerLM
from gpt2xl.nn_utils import cross_entropy
from gpt2xl.optimizer import AdamW

DEVICE = "cuda:0"
CFG = dict(vocab_size=1000, context_length=128, d_model=256, num_layers=4,
           num_heads=4, d_ff=688, rope_theta=10000.0, tie_embeddings=True)
STEPS = 400


def batch(seed: int, bs: int = 4):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, CFG["vocab_size"], (bs, CFG["context_length"] + 1), generator=g)
    return ids[:, :-1].to(DEVICE), ids[:, 1:].to(DEVICE)


def train(variant: str) -> list[float]:
    torch.manual_seed(0)
    model = TransformerLM(**CFG).to(DEVICE)
    opt = AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                eps=1e-8, weight_decay=0.1)
    losses = []
    for i in range(STEPS):
        x, y = batch(1000 + i)
        opt.zero_grad(set_to_none=True)
        # bf16 forward, matching the FSDP MixedPrecisionPolicy param_dtype.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        if variant == "baseline":            # manual loss on fp32 logits
            loss = cross_entropy(logits.float(), y)
        elif variant == "b3a":               # fused loss on fp32 logits
            lg = logits.float()
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1))
        else:                                # b3b: fused loss on bf16 logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


def main() -> None:
    curves = {v: train(v) for v in ["baseline", "b3a", "b3b"]}
    base = curves["baseline"]

    print(f"=== B3b convergence gate ({STEPS} steps, B4-style trajectory standard) ===")
    print(f"{'variant':<10} {'step100':>9} {'step200':>9} {'step400':>9} "
          f"{'d_final':>10} {'max|d|':>10}  verdict")
    ok = True
    for v, c in curves.items():
        d = c[-1] - base[-1]
        maxd = max(abs(a - b) for a, b in zip(c, base))
        if v == "baseline":
            verdict = "baseline"
        else:
            spiked = any(not math.isfinite(x) for x in c) or max(c[10:]) > base[0] + 1
            passed = abs(d) < 0.01 and not spiked
            verdict = "PASS" if passed else "FAIL"
            if v == "b3b":
                ok = passed
        print(f"{v:<10} {c[99]:>9.4f} {c[199]:>9.4f} {c[-1]:>9.4f} "
              f"{d:>10.2e} {maxd:>10.2e}  {verdict}")

    # A systematic bias would show as a one-sided mean delta; noise averages out.
    tail = slice(STEPS // 2, None)
    bias = sum(curves["b3b"][tail]) / len(base[tail]) - sum(base[tail]) / len(base[tail])
    print(f"\nsecond-half mean loss delta (b3b - baseline): {bias:+.3e}")
    print("A one-sided bias here would mean bf16 logits systematically shift the")
    print("objective, not just add noise — that is the failure mode to fear at 1.5B.")
    print(f"\nB3b trajectory gate: {'PASS' if ok else 'FAIL'}")
    print("NOTE: 400 steps at 4 layers cannot rule out late-training instability.")


if __name__ == "__main__":
    main()
