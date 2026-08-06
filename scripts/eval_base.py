"""Base-model evaluation for the xl-full GPT-2 XL run: MMLU + validation perplexity.

Both metrics are likelihood-based, which is the right way to score a *base* model
(one that has not been instruction-tuned): we never ask the model to generate an
answer, only to score candidate continuations.

MMLU (4-way multiple choice) is scored by comparing log P(option | question) across
the four options and taking the argmax. Two scorings are reported because option
lengths differ:
  - sum   : total log-prob of the option tokens (favors short options)
  - mean  : per-token log-prob, i.e. length-normalized

Perplexity is exp(mean token cross-entropy) over the validation stream, computed on
a deterministic stride of non-overlapping windows so the number is reproducible
(unlike train_xl.py's eval, which samples random windows).

Usage:
    CUDA_VISIBLE_DEVICES=0 uv run python scripts/eval_base.py \
        --run-dir results/runs/xl-full-full \
        --tokenizer-dir data/tokenizers/owt-32k \
        --mmlu-dir /path/to/mmlu \
        --val-data data/fineweb_valid.bin \
        --num-shots 0
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from gpt2xl.model_xl import TransformerLM
from gpt2xl.tokenizer import Tokenizer

CHOICES = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--tokenizer-dir", required=True)
    p.add_argument("--mmlu-dir", default=None, help="skip MMLU if omitted")
    p.add_argument("--val-data", default=None, help="skip perplexity if omitted")
    p.add_argument("--num-shots", type=int, default=0, help="few-shot examples from dev split")
    p.add_argument("--batch-size", type=int, default=8, help="options scored per forward")
    p.add_argument("--ppl-windows", type=int, default=200, help="non-overlapping windows to score")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--limit-per-subject", type=int, default=None, help="debug: cap questions")
    p.add_argument("--out", default=None, help="default <run-dir>/eval_base.json")
    return p.parse_args()


def load_model(run_dir: Path, device: str, dtype: torch.dtype) -> tuple[TransformerLM, dict]:
    config = json.loads((run_dir / "config.json").read_text())
    model = TransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=config["rope_theta"],
        tie_embeddings=config.get("tie_embeddings", False),
    )
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    model = model.to(device=device, dtype=dtype).eval()
    print(f"loaded step {ckpt.get('step')}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.3f}B params, dtype={dtype}")
    return model, config


# --------------------------------------------------------------------------- #
# MMLU
# --------------------------------------------------------------------------- #


def format_question(row: list[str], with_answer: bool) -> str:
    """Render one MMLU row in the standard Hendrycks prompt format."""
    q, a, b, c, d, ans = row[0], row[1], row[2], row[3], row[4], row[5]
    text = f"{q.strip()}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"
    if with_answer:
        text += f" {ans}"
    return text


def subject_name(path: Path) -> str:
    return path.stem.rsplit("_", 1)[0]


def build_prompt(subject: str, shots: list[list[str]], row: list[str]) -> str:
    header = (
        f"The following are multiple choice questions (with answers) about "
        f"{subject.replace('_', ' ')}.\n\n"
    )
    parts = [header]
    for shot in shots:
        parts.append(format_question(shot, with_answer=True) + "\n\n")
    parts.append(format_question(row, with_answer=False))
    return "".join(parts)


@torch.no_grad()
def score_continuations(
    model: TransformerLM,
    prompt_ids: list[int],
    cont_id_lists: list[list[int]],
    device: str,
    context_length: int,
) -> tuple[list[float], list[float]]:
    """Return (sum_logprob, mean_logprob) for each continuation given the prompt.

    All four options share the same prompt, so they are batched into one forward.
    Sequences are right-padded; padded positions are masked out of the sum.
    """
    seqs, cont_lens = [], []
    for cont in cont_id_lists:
        ids = prompt_ids + cont
        # Truncate from the LEFT so the question and the option stay intact.
        if len(ids) > context_length:
            ids = ids[-context_length:]
        seqs.append(ids)
        cont_lens.append(len(cont))

    max_len = max(len(s) for s in seqs)
    batch = torch.zeros(len(seqs), max_len, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, device=device)

    logits = model(batch).float()
    logprobs = torch.log_softmax(logits, dim=-1)

    sums, means = [], []
    for i, s in enumerate(seqs):
        n_cont = cont_lens[i]
        total = 0.0
        # Token at position j is predicted by logits at position j-1.
        for j in range(len(s) - n_cont, len(s)):
            total += logprobs[i, j - 1, s[j]].item()
        sums.append(total)
        means.append(total / max(n_cont, 1))
    return sums, means


def eval_mmlu(model, tokenizer, mmlu_dir: Path, args, context_length: int) -> dict:
    test_files = sorted((mmlu_dir / "test").glob("*.csv"))
    dev_dir = mmlu_dir / "dev"
    per_subject: dict[str, dict] = {}
    tot_sum = tot_mean = tot_n = 0
    t0 = time.perf_counter()

    for fi, tf in enumerate(test_files):
        subj = subject_name(tf)
        rows = [r for r in csv.reader(open(tf)) if len(r) >= 6]
        if args.limit_per_subject:
            rows = rows[: args.limit_per_subject]

        shots: list[list[str]] = []
        if args.num_shots > 0:
            dev_file = dev_dir / f"{subj}_dev.csv"
            if dev_file.exists():
                shots = [r for r in csv.reader(open(dev_file)) if len(r) >= 6][: args.num_shots]

        n_sum = n_mean = 0
        for row in rows:
            prompt = build_prompt(subj, shots, row)
            prompt_ids = tokenizer.encode(prompt)
            # Score " A" / " B" / " C" / " D" as the continuation.
            conts = [tokenizer.encode(f" {c}") for c in CHOICES]
            sums, means = score_continuations(
                model, prompt_ids, conts, args.device, context_length
            )
            gold = CHOICES.index(row[5].strip())
            if int(np.argmax(sums)) == gold:
                n_sum += 1
            if int(np.argmax(means)) == gold:
                n_mean += 1

        per_subject[subj] = {
            "n": len(rows),
            "acc_sum": n_sum / len(rows) if rows else 0.0,
            "acc_mean": n_mean / len(rows) if rows else 0.0,
        }
        tot_sum += n_sum
        tot_mean += n_mean
        tot_n += len(rows)
        if (fi + 1) % 10 == 0 or fi == len(test_files) - 1:
            el = time.perf_counter() - t0
            print(f"  [{fi+1}/{len(test_files)}] {tot_n} questions, "
                  f"acc_sum {tot_sum/tot_n:.4f}, acc_mean {tot_mean/tot_n:.4f}, {el:.0f}s",
                  flush=True)

    return {
        "num_questions": tot_n,
        "num_shots": args.num_shots,
        "accuracy_sum": tot_sum / tot_n if tot_n else 0.0,
        "accuracy_mean_normalized": tot_mean / tot_n if tot_n else 0.0,
        "random_baseline": 0.25,
        "per_subject": per_subject,
    }


# --------------------------------------------------------------------------- #
# Perplexity
# --------------------------------------------------------------------------- #


@torch.no_grad()
def eval_perplexity(model, val_path: str, args, context_length: int) -> dict:
    """Mean token cross-entropy over deterministic non-overlapping windows."""
    data = np.memmap(val_path, dtype=np.uint16, mode="r")
    n_windows = min(args.ppl_windows, (len(data) - 1) // context_length)
    total_nll, total_tokens = 0.0, 0

    for w in range(0, n_windows, args.batch_size):
        batch_idx = range(w, min(w + args.batch_size, n_windows))
        xs, ys = [], []
        for i in batch_idx:
            s = i * context_length
            xs.append(data[s : s + context_length].astype(np.int64))
            ys.append(data[s + 1 : s + 1 + context_length].astype(np.int64))
        x = torch.from_numpy(np.stack(xs)).to(args.device)
        y = torch.from_numpy(np.stack(ys)).to(args.device)
        logits = model(x).float()
        # Sum (not mean) so windows weight by token count.
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
        )
        total_nll += nll.item()
        total_tokens += y.numel()

    mean_nll = total_nll / total_tokens
    return {
        "windows": n_windows,
        "tokens": total_tokens,
        "loss": mean_nll,
        "perplexity": float(np.exp(mean_nll)),
        "note": "tokenizer-specific; comparable only across checkpoints of this tokenizer",
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    model, config = load_model(run_dir, args.device, dtype)
    context_length = config["context_length"]
    tokenizer = Tokenizer.from_files(
        f"{args.tokenizer_dir}/vocab.json",
        f"{args.tokenizer_dir}/merges.txt",
        special_tokens=["<|endoftext|>"],
    )

    results: dict = {"run_dir": str(run_dir), "dtype": args.dtype}

    if args.val_data:
        print("\n=== perplexity ===", flush=True)
        results["perplexity"] = eval_perplexity(model, args.val_data, args, context_length)
        r = results["perplexity"]
        print(f"  loss {r['loss']:.4f}  ppl {r['perplexity']:.2f}  ({r['tokens']:,} tokens)")

    if args.mmlu_dir:
        print(f"\n=== MMLU ({args.num_shots}-shot) ===", flush=True)
        results["mmlu"] = eval_mmlu(model, tokenizer, Path(args.mmlu_dir), args, context_length)
        m = results["mmlu"]
        print(f"  accuracy (sum)        {m['accuracy_sum']:.4f}")
        print(f"  accuracy (len-norm)   {m['accuracy_mean_normalized']:.4f}")
        print(f"  random baseline       0.2500")

    out_path = Path(args.out) if args.out else run_dir / "eval_base.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
