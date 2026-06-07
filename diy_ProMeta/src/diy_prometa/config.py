from dataclasses import dataclass


@dataclass(frozen=True)
class TaskConfig:
    """Controls how each disease task is converted into support/query sets."""

    support_size: int = 4
    max_support_size: int = 32
    query_size: int = 128
    query_case_fraction: float = 0.25
    seed: int = 42

    def validate(self) -> None:
        if self.support_size < 2 or self.support_size % 2 != 0:
            raise ValueError("support_size must be an even integer >= 2.")
        if self.max_support_size < self.support_size:
            raise ValueError("max_support_size must be >= support_size.")
        if self.max_support_size % 2 != 0:
            raise ValueError("max_support_size must be even.")
        if self.query_size < 2:
            raise ValueError("query_size must be >= 2.")
        if not 0.0 < self.query_case_fraction < 1.0:
            raise ValueError("query_case_fraction must be between 0 and 1.")


@dataclass(frozen=True)
class ModelConfig:
    """Small default model settings. We will use this in later steps."""

    embed_dim: int = 64
    num_heads: int = 2
    num_layers: int = 2
    dropout: float = 0.5
    num_aux_tokens: int = 32


@dataclass(frozen=True)
class TrainConfig:
    """Training settings for the future Meta-SGD loop."""

    inner_lr: float = 0.005
    outer_lr: float = 1e-4
    inner_steps: int = 5
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    l1_lambda: float = 1e-3
