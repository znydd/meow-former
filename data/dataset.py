import json
from pathlib import Path

import numpy as np
import torch


class MemmapDataLoader:
    """Zero-copy memory-mapped token shard reader for fast LLM pretraining.

    Supports:
      - Random window sampling for training (`get_batch`)
      - Deterministic evenly-spaced batch iteration for validation (`iter_val_batches`)
    """

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text())
        self.dtype = np.dtype(self.meta["dtype"])
        self.train_data = np.memmap(self.data_dir / "train.bin", dtype=self.dtype, mode="r")
        self.val_data = np.memmap(self.data_dir / "val.bin", dtype=self.dtype, mode="r")

    def _slice_batch(
        self,
        data: np.memmap,
        starts: np.ndarray,
        context_length: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Vectorized gather of (B, T + 1) windows in one numpy indexing op
        offsets = starts[:, None] + np.arange(context_length + 1)[None, :]
        chunk = torch.from_numpy(data[offsets].astype(np.int64))
        x = chunk[:, :-1]
        y = chunk[:, 1:]

        if device.startswith("cuda"):
            return (
                x.pin_memory().to(device, non_blocking=True),
                y.pin_memory().to(device, non_blocking=True),
            )
        return x.to(device), y.to(device)

    def get_batch(
        self,
        split: str,
        batch_size: int,
        context_length: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        max_start = len(data) - context_length - 1
        if max_start <= 0:
            raise ValueError(
                f"{split}.bin ({len(data)} tokens) is too small for context_length={context_length}"
            )
        starts = np.random.randint(0, max_start, size=(batch_size,))
        return self._slice_batch(data, starts, context_length, device)

    def iter_val_batches(
        self,
        batch_size: int,
        context_length: int,
        num_batches: int,
        device: str,
    ):
        """Yield deterministic validation batches evenly spread across val.bin."""
        data = self.val_data
        max_start = len(data) - context_length - 1
        if max_start <= 0:
            raise ValueError(
                f"val.bin ({len(data)} tokens) is too small for context_length={context_length}"
            )

        total_windows = num_batches * batch_size
        all_starts = np.linspace(0, max_start - 1, num=total_windows, dtype=np.int64)
        for b in range(num_batches):
            starts = all_starts[b * batch_size : (b + 1) * batch_size]
            yield self._slice_batch(data, starts, context_length, device)
