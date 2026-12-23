import argparse
import json
from pathlib import Path

import torch

from data.dataset import MemmapDataLoader
from engine.evaluator import evaluate
from models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on a processed dataset.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data_dir (e.g. OOD val set)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=50)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]

    data_dir = args.data_dir or Path(cfg["data_dir"])
    data = MemmapDataLoader(data_dir)

    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])

    amp_dtype = None
    if device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    metrics = evaluate(
        model,
        data,
        batch_size=args.batch_size,
        context_length=cfg["model"]["context_length"],
        eval_batches=args.eval_batches,
        device=device,
        amp_dtype=amp_dtype,
    )
    print(json.dumps({"ckpt": str(args.ckpt), "data_dir": str(data_dir), **metrics}, indent=2))


if __name__ == "__main__":
    main()
