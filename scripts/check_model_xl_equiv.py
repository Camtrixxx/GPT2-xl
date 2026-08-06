"""Numerical equivalence check: model_xl (FlashAttention) vs model (A1 hand-written).

Builds the same tiny TransformerLM twice, copies weights from the A1 model into the
XL model, and compares logits on random tokens. The only difference between the two
is the attention kernel, so outputs should match to within fp tolerance. Run on one
GPU (fp32) to isolate the kernel difference from bf16 noise:

    CUDA_VISIBLE_DEVICES=0 uv run python scripts/check_model_xl_equiv.py
"""

import torch

from gpt2xl.model import TransformerLM as RefLM
from gpt2xl.model_xl import TransformerLM as XLLM

torch.manual_seed(0)
device = "cuda"
cfg = dict(vocab_size=256, context_length=64, d_model=128, num_layers=3,
           num_heads=4, d_ff=256, rope_theta=10000.0, tie_embeddings=True)

ref = RefLM(**cfg).to(device).eval()
xl = XLLM(**cfg).to(device).eval()
# Copy weights so only the attention math can differ.
xl.load_state_dict(ref.state_dict())

x = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]), device=device)
with torch.no_grad():
    lr = ref(x)
    lx = xl(x)

max_abs = (lr - lx).abs().max().item()
rel = max_abs / lr.abs().max().item()
print(f"logits max|Δ| = {max_abs:.3e}   relative = {rel:.3e}")

# Gradient check too: same loss.backward() should give matching grads.
from gpt2xl.nn_utils import cross_entropy
y = torch.randint(0, cfg["vocab_size"], (2, cfg["context_length"]), device=device)
for m in (ref, xl):
    m.zero_grad()
def gnorm(m):
    m.train()
    loss = cross_entropy(m(x), y)
    loss.backward()
    return loss.item(), torch.cat([p.grad.flatten() for p in m.parameters()]).norm().item()
lref, gref = gnorm(ref)
lxl, gxl = gnorm(xl)
print(f"loss ref={lref:.6f} xl={lxl:.6f}  Δ={abs(lref-lxl):.3e}")
print(f"grad-norm ref={gref:.6f} xl={gxl:.6f}  rel Δ={abs(gref-gxl)/gref:.3e}")

ok = max_abs < 1e-3 and abs(lref - lxl) < 1e-4
print("PASS" if ok else "FAIL")
