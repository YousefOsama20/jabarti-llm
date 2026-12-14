"""
config.py -- the single source of truth for every model dimension
"""

import math
import random
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ModelConfig:
    vocab_size: int = 32_000    
    d_model: int = 768          # Embedding Dim width
    d_ff: int | None = None     # defaults to 4 * d_model, GPT-2's ratio
    max_seq_len: int = 1024
    dropout: float = 0.1
    n_layers: int = 12

    n_heads: int = 12
    qkv_bias: bool = False
    pad_id: int = 0
    tie_weights: bool = True

    def __post_init__(self):
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model

    @property
    def d_k(self):
        """The width of one head's Query, Key and Value vectors."""
        return self.d_model // self.n_heads

    @classmethod
    def jabarti(cls):
        return cls(
            d_model=512, n_heads=8, n_layers=8,
            dropout=0.05
        )
    
