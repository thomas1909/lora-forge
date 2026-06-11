"""Run configs: every training run is reproducible from its YAML alone."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class LoraParams(BaseModel):
    rank: int = 16
    alpha: int = 32              # convention: 2x rank
    dropout: float = 0.05
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])


class TrainParams(BaseModel):
    base_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation: int = 4
    use_qlora: bool = True       # 4-bit quantization for consumer GPUs
    early_stopping_patience: int = 2
    seed: int = 42


class RunConfig(BaseModel):
    name: str
    lora: LoraParams = Field(default_factory=LoraParams)
    train: TrainParams = Field(default_factory=TrainParams)
    dataset_path: str = "data/raw_examples.jsonl"
    notes: str = ""


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def sweep_grid(base: RunConfig, ranks: list[int], lrs: list[float],
               epoch_options: list[int]) -> list[RunConfig]:
    """Hyperparameter sweep: one RunConfig per combination, alpha kept at 2x rank."""
    runs = []
    for rank in ranks:
        for lr in lrs:
            for epochs in epoch_options:
                cfg = base.model_copy(deep=True)
                cfg.name = f"{base.name}-r{rank}-lr{lr:g}-e{epochs}"
                cfg.lora.rank = rank
                cfg.lora.alpha = 2 * rank
                cfg.train.learning_rate = lr
                cfg.train.epochs = epochs
                runs.append(cfg)
    return runs
