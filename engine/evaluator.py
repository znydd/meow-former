import math

import torch

from data.dataset import MemmapDataLoader
from models.base import BaseLM


@torch.no_grad()
def evaluate(
    model: BaseLM,
    data: MemmapDataLoader,
    batch_size: int,
    context_length: int,
    eval_batches: int,
    device: str,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Evaluate a model deterministically on held-out validation shards.

    Always scores pure cross-entropy loss (`ce_loss`) so dense models and
    future MoE models (which also have routing aux losses) are compared fairly.
    """
    was_training = model.training
    model.eval()

    use_amp = amp_dtype is not None and device.startswith("cuda")
    total_ce = 0.0
    extra_sums: dict[str, float] = {}
    n_batches = 0

    for x, y in data.iter_val_batches(batch_size, context_length, eval_batches, device):
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss, metrics = model(x, y)

        ce = metrics.get("ce_loss", loss)
        total_ce += ce.item()
        for k, v in metrics.items():
            if k != "ce_loss":
                extra_sums[k] = extra_sums.get(k, 0.0) + v.item()
        n_batches += 1

    if was_training:
        model.train()

    val_ce = total_ce / max(1, n_batches)
    val_ppl = math.exp(min(val_ce, 20.0))
    bytes_per_token = data.meta["val_bytes"] / max(1, data.meta["val_tokens"])
    val_bpb = val_ce / (bytes_per_token * math.log(2))

    result = {
        "val_ce_loss": val_ce,
        "val_ppl": val_ppl,
        "val_bpb": val_bpb,
    }
    for k, total in extra_sums.items():
        result[f"val_{k}"] = total / max(1, n_batches)
    return result
