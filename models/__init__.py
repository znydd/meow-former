from models.base import BaseLM
from models.gpt2 import GPT2Model

MODEL_REGISTRY: dict[str, type[BaseLM]] = {
    "gpt2": GPT2Model,
}


def build_model(model_cfg: dict) -> BaseLM:
    arch = model_cfg["arch"]
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[arch](model_cfg)
