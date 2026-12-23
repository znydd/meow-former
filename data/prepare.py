import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from data.tokenizers import build_tokenizer


def prepare_local(
    input_path: Path, out_dir: Path, tok_name: str, val_ratio: float
) -> None:
    tok = build_tokenizer(tok_name)
    text = input_path.read_text(encoding="utf-8")
    split_idx = int(len(text) * (1.0 - val_ratio))
    train_text, val_text = text[:split_idx], text[split_idx:]

    dtype = np.uint16 if tok.vocab_size < 65536 else np.uint32
    train_ids = np.array(tok.encode(train_text), dtype=dtype)
    val_ids = np.array(tok.encode(val_text), dtype=dtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")

    meta = {
        "source": "local",
        "input": str(input_path),
        "tokenizer": tok_name,
        "vocab_size": tok.vocab_size,
        "eot_token": tok.eot_token,
        "dtype": str(np.dtype(dtype)),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_bytes": len(train_text.encode("utf-8")),
        "val_bytes": len(val_text.encode("utf-8")),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Prepared local dataset in {out_dir}:\n{json.dumps(meta, indent=2)}")


def prepare_hf(
    dataset_name: str,
    subset: str | None,
    text_field: str,
    out_dir: Path,
    tok_name: str,
    max_tokens: int,
    val_tokens_target: int,
) -> None:
    from datasets import load_dataset

    tok = build_tokenizer(tok_name)
    dtype = np.uint16 if tok.vocab_size < 65536 else np.uint32
    out_dir.mkdir(parents=True, exist_ok=True)

    # Streaming avoids downloading multi-gigabyte datasets when you only want a compact slice.
    ds = load_dataset(dataset_name, subset, split="train", streaming=True)

    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"
    val_buf: list[int] = []
    train_buf: list[int] = []
    val_tokens = train_tokens = val_bytes = train_bytes = 0

    with open(val_path, "wb") as fv, open(train_path, "wb") as ft:
        pbar = tqdm(total=max_tokens + val_tokens_target, unit="tok", desc="Tokenizing")
        for row in ds:
            text = row.get(text_field, "")
            if not text:
                continue

            ids = tok.encode(text)
            ids.append(tok.eot_token)
            n_bytes = len(text.encode("utf-8"))

            if val_tokens < val_tokens_target:
                val_buf.extend(ids)
                val_tokens += len(ids)
                val_bytes += n_bytes
                if len(val_buf) >= 250_000:
                    np.array(val_buf, dtype=dtype).tofile(fv)
                    val_buf.clear()
            else:
                train_buf.extend(ids)
                train_tokens += len(ids)
                train_bytes += n_bytes
                if len(train_buf) >= 500_000:
                    np.array(train_buf, dtype=dtype).tofile(ft)
                    train_buf.clear()

            pbar.update(len(ids))
            if train_tokens >= max_tokens:
                break

        if val_buf:
            np.array(val_buf, dtype=dtype).tofile(fv)
        if train_buf:
            np.array(train_buf, dtype=dtype).tofile(ft)
        pbar.close()

    meta = {
        "source": "hf",
        "dataset": dataset_name,
        "subset": subset,
        "tokenizer": tok_name,
        "vocab_size": tok.vocab_size,
        "eot_token": tok.eot_token,
        "dtype": str(np.dtype(dtype)),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Prepared HF dataset in {out_dir}:\n{json.dumps(meta, indent=2)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-tokenize a local or HF dataset into .bin shards."
    )
    parser.add_argument("--source", choices=["local", "hf"], required=True)
    parser.add_argument(
        "--name", required=True, help="Output prefix, e.g. fineweb_edu or verdict"
    )
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument(
        "--input", type=Path, help="Local .txt path (when --source local)"
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--dataset", help="HF dataset repo, e.g. HuggingFaceFW/fineweb-edu"
    )
    parser.add_argument(
        "--subset", default=None, help="HF dataset config/subset, e.g. sample-10BT"
    )
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--max-tokens", type=int, default=50_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    args = parser.parse_args()

    out_dir = Path("data/processed") / f"{args.name}__{args.tokenizer}"
    if args.source == "local":
        if args.input is None:
            parser.error("--input is required when --source local")
        prepare_local(args.input, out_dir, args.tokenizer, args.val_ratio)
    else:
        if not args.dataset:
            parser.error("--dataset is required when --source hf")
        prepare_hf(
            args.dataset,
            args.subset,
            args.text_field,
            out_dir,
            args.tokenizer,
            args.max_tokens,
            args.val_tokens,
        )


if __name__ == "__main__":
    main()
