"""Numerical-equivalence gate for experiments B3 (loss impl) and B4 (optimizer impl).

Two different standards, because the two changes make different promises:

  B3 (loss implementation) SHOULD be mathematically equivalent. F.cross_entropy
  computes the same quantity as the repo's hand-written version; any difference
  comes only from floating-point associativity and fusion order.
      gate: |loss delta| < 1e-5, relative grad-norm delta < 1e-4

  B4 (optimizer implementation) is NOT step-wise equivalent. fused/foreach kernels
  order their arithmetic differently, so a single step already differs and the gap
  compounds. Demanding delta == 0 here would wrongly reject a correct optimization.
      gate: loss after 200 steps within 0.01, no spikes, no systematic drift

Single process, single GPU, no FSDP — this isolates the implementation change from
any sharding effects. Small model so it runs in seconds.

Usage:
    CUDA_VISIBLE_DEVICES=7 uv run python scripts/check_exp_equivalence.py
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F

from gpt2xl.model_xl import TransformerLM
from gpt2xl.nn_utils import cross_entropy
from gpt2xl.optimizer import AdamW

DEVICE = "cuda:0"
CFG = dict(vocab_size=1000, context_length=128, d_model=256, num_layers=4,
           num_heads=4, d_ff=688, rope_theta=10000.0, tie_embeddings=True)


def make_model(seed: int = 0) -> TransformerLM:
    torch.manual_seed(seed)
    return TransformerLM(**CFG).to(DEVICE)


def batch(seed: int, bs: int = 4):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, CFG["vocab_size"], (bs, CFG["context_length"] + 1), generator=g)
    return ids[:, :-1].to(DEVICE), ids[:, 1:].to(DEVICE)


def grad_norm(model) -> float:
    return float(torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters()
                                if p.grad is not None)))


def loss_manual(logits, y, upcast: bool):
    if upcast:
        logits = logits.float()
    return cross_entropy(logits, y)


def loss_fused(logits, y, upcast: bool):
    if upcast:
        logits = logits.float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


# --------------------------------------------------------------------------- #
# B3: loss implementation — expect mathematical equivalence
# --------------------------------------------------------------------------- #

def gate_b3() -> bool:
    print("=== B3 gate: loss implementation (expect math equivalence) ===")
    print(f"{'variant':<34} {'loss':>12} {'d_loss':>11} {'gnorm':>10} {'rel_d':>10}  verdict")
    x, y = batch(1)

    results = {}
    for name, fn, upcast in [
        ("manual + .float()  [baseline]", loss_manual, True),
        ("fused  + .float()   [B3a]", loss_fused, True),
        ("fused, no .float()  [B3b]", loss_fused, False),
        ("manual, no .float() [ref]", loss_manual, False),
    ]:
        model = make_model()
        model.zero_grad()
        # bf16 forward, matching the FSDP MixedPrecisionPolicy param_dtype.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = fn(logits, y, upcast)
        loss.backward()
        results[name] = (loss.item(), grad_norm(model))

    base_key = "manual + .float()  [baseline]"
    base_loss, base_gn = results[base_key]
    ok = True
    for name, (lv, gn) in results.items():
        dl = lv - base_loss
        rel = abs(gn - base_gn) / base_gn if base_gn else 0.0
        if name == base_key:
            verdict = "baseline"
        elif "B3a" in name:
            passed = abs(dl) < 1e-5 and rel < 1e-4
            verdict = "PASS" if passed else "FAIL"
            ok &= passed
        else:
            verdict = "info"
        print(f"{name:<34} {lv:>12.6f} {dl:>11.2e} {gn:>10.4f} {rel:>10.2e}  {verdict}")

    print("\nB3a must pass the gate (|d_loss|<1e-5, rel_gnorm<1e-4).")
    print("B3b changes the numerical path on purpose (bf16 logits into the loss),")
    print("so it is reported for information, not gated on equivalence.")
    return ok


# --------------------------------------------------------------------------- #
# B4: optimizer implementation — expect trajectory agreement, not step equality
# --------------------------------------------------------------------------- #

def train_short(optim_impl: str, steps: int = 200) -> list[float]:
    model = make_model()
    if optim_impl == "custom":
        opt = AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                    eps=1e-8, weight_decay=0.1)
    else:
        kw = {"fused": True} if optim_impl == "fused" else {"foreach": True}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                                eps=1e-8, weight_decay=0.1, **kw)
    losses = []
    for i in range(steps):
        x, y = batch(1000 + i)
        opt.zero_grad(set_to_none=True)
        loss = cross_entropy(model(x).float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


def gate_b4() -> bool:
    print("\n=== B4 gate: optimizer implementation (expect trajectory agreement) ===")
    curves = {impl: train_short(impl) for impl in ["custom", "fused", "foreach"]}
    base = curves["custom"]
    print(f"{'impl':<10} {'step50':>9} {'step100':>9} {'step200':>9} {'d_final':>10}  verdict")
    ok = True
    for impl, c in curves.items():
        d = c[-1] - base[-1]
        if impl == "custom":
            verdict = "baseline"
        else:
            spiked = any(not math.isfinite(v) for v in c) or max(c[10:]) > base[0] + 1
            passed = abs(d) < 0.01 and not spiked
            verdict = "PASS" if passed else "FAIL"
            ok &= passed
        print(f"{impl:<10} {c[49]:>9.4f} {c[99]:>9.4f} {c[-1]:>9.4f} {d:>10.2e}  {verdict}")
    print("\nGate: |d_final| < 0.01 and no spikes. Step-wise equality is NOT required.")
    return ok


if __name__ == "__main__":
    b3 = gate_b3()
    b4 = gate_b4()
    print(f"\n{'='*60}\nB3 gate: {'PASS' if b3 else 'FAIL'}    B4 gate: {'PASS' if b4 else 'FAIL'}")
