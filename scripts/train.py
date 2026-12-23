import argparse
from pathlib import Path

import yaml

from data.dataset import MemmapDataLoader
from engine.trainer import Trainer
from models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a language model from a YAML experiment config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML config")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint .pt to resume from")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    data = MemmapDataLoader(cfg["data_dir"])
    cfg["model"]["vocab_size"] = data.meta["vocab_size"]

    model = build_model(cfg["model"])
    trainer = Trainer(model, data, cfg, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
