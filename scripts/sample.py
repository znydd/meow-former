import argparse
from pathlib import Path

import torch
import yaml

from data.tokenizers import build_tokenizer
from engine.generate import generate
from models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a checkpoint or an untrained config.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckpt", type=Path, help="Path to saved checkpoint .pt")
    group.add_argument("--config", type=Path, help="Path to YAML config (untrained smoke test)")
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--tokenizer", type=str, default=None, help="Override tokenizer name")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        cfg = ckpt["cfg"]
        model = build_model(cfg["model"]).to(device)
        model.load_state_dict(ckpt["model"])
    else:
        cfg = yaml.safe_load(args.config.read_text())
        model = build_model(cfg["model"]).to(device)

    tok_name = args.tokenizer or Path(cfg["data_dir"]).name.split("__")[-1]
    tokenizer = build_tokenizer(tok_name)

    print(f"Device: {device} | Total params: {model.num_parameters():,} | Non-emb: {model.num_parameters(non_embedding=True):,}")
    ids = tokenizer.encode(args.prompt)
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    out = generate(
        model,
        idx,
        max_new_tokens=args.max_tokens,
        context_size=cfg["model"]["context_length"],
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=tokenizer.eot_token,
    )
    print("\n--- Generated ---")
    print(tokenizer.decode(out.squeeze(0).tolist()))


if __name__ == "__main__":
    main()
