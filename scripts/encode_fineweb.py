"""Encode the FineWeb-Edu 10BT parquet corpus into a uint16 token stream.

Reads every parquet file's `text` column, appends an <|endoftext|> token after
each document, BPE-encodes in parallel (one job per parquet row group), and
streams the resulting token IDs to a flat .bin file (uint16, little-endian) so we
never hold the full ~20GB token array in memory at once. A trailing fraction of
the tokens is split off as a validation set.

Usage:
    python scripts/encode_fineweb.py \
        --tokenizer-dir data/tokenizers/owt-32k \
        --parquet-dir data/fineweb_raw/sample/10BT \
        --out-dir data --prefix fineweb --val-frac 0.005

Output: data/fineweb_train.bin, data/fineweb_valid.bin (uint16),
plus a fineweb_meta.json recording token counts and dtype for the loader.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

_TOKENIZER = None
_EOT_ID = None


def _init_worker(tokenizer_dir: str, special_tokens: list[str]) -> None:
    global _TOKENIZER, _EOT_ID
    from gpt2xl.tokenizer import Tokenizer

    _TOKENIZER = Tokenizer.from_files(
        f"{tokenizer_dir}/vocab.json", f"{tokenizer_dir}/merges.txt", special_tokens
    )
    _EOT_ID = _TOKENIZER.encode(special_tokens[0])[0]


def _encode_row_group(job: tuple[str, int]) -> np.ndarray:
    """Encode one parquet row group into a uint16 array; each doc ends with EOT."""
    path, rg = job
    table = pq.ParquetFile(path).read_row_group(rg, columns=["text"])
    texts = table.column("text").to_pylist()
    ids: list[int] = []
    for text in texts:
        if not text:
            continue
        ids.extend(_TOKENIZER.encode(text))
        ids.append(_EOT_ID)  # document separator
    return np.array(ids, dtype=np.uint16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--parquet-dir", required=True)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--prefix", default="fineweb")
    parser.add_argument("--special-tokens", nargs="*", default=["<|endoftext|>"])
    parser.add_argument("--num-processes", type=int, default=64)
    parser.add_argument("--val-frac", type=float, default=0.005)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{args.prefix}_train.bin"
    valid_path = out_dir / f"{args.prefix}_valid.bin"

    # Resolve EOT id once in the main process (workers set their own copy).
    from gpt2xl.tokenizer import Tokenizer
    _tk = Tokenizer.from_files(
        f"{args.tokenizer_dir}/vocab.json", f"{args.tokenizer_dir}/merges.txt",
        args.special_tokens,
    )
    eot_id = _tk.encode(args.special_tokens[0])[0]
    del _tk

    # Build one job per (file, row_group) for balanced parallelism.
    parquet_files = sorted(Path(args.parquet_dir).glob("*.parquet"))
    if not parquet_files:
        raise SystemExit(f"no parquet files under {args.parquet_dir}")
    jobs: list[tuple[str, int]] = []
    for pf in parquet_files:
        n_rg = pq.ParquetFile(pf).num_row_groups
        jobs.extend((str(pf), rg) for rg in range(n_rg))
    print(f"{len(parquet_files)} files, {len(jobs)} row-group jobs", flush=True)

    # First pass streams everything to the train .bin; we then carve the tail
    # into valid. Writing incrementally keeps peak memory at one row group.
    t0 = time.perf_counter()
    total = 0
    with open(train_path, "wb") as out_f, Pool(
        processes=args.num_processes,
        initializer=_init_worker,
        initargs=(args.tokenizer_dir, args.special_tokens),
    ) as pool:
        # imap keeps file/row-group order (contiguous docs) while streaming.
        for i, part in enumerate(pool.imap(_encode_row_group, jobs, chunksize=1)):
            part.tofile(out_f)
            total += len(part)
            if (i + 1) % 50 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  {i+1}/{len(jobs)} jobs, {total:,} tokens, "
                      f"{total/elapsed/1e6:.2f} Mtok/s", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"encoded {total:,} tokens in {elapsed:.0f}s "
          f"({total/elapsed/1e6:.2f} Mtok/s)", flush=True)

    # Split: move the trailing val_frac of tokens into valid.bin via memmap
    # (no full load). Train file is then truncated to the remaining head.
    n_val = int(total * args.val_frac)
    n_train = total - n_val
    mm = np.memmap(train_path, dtype=np.uint16, mode="r+", shape=(total,))
    mm[n_train:].tofile(valid_path)          # tail -> valid
    mm.flush()
    del mm
    # Truncate train.bin to the head in place.
    with open(train_path, "r+b") as f:
        f.truncate(n_train * 2)  # uint16 = 2 bytes

    meta = {
        "dtype": "uint16", "total_tokens": total,
        "train_tokens": n_train, "valid_tokens": n_val,
        "tokenizer": args.tokenizer_dir, "vocab_size": 32000,
        "eot_id": eot_id,
    }
    with open(out_dir / f"{args.prefix}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"train {n_train:,} tok -> {train_path}")
    print(f"valid {n_val:,} tok -> {valid_path}")


if __name__ == "__main__":
    main()
