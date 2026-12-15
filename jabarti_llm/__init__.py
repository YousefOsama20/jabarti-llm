"""
jabarti_llm -- a bilingual (Arabic + English) GPT, built from scratch.
"""

from jabarti_llm.config import GenerationConfig, ModelConfig
from jabarti_llm.data import (
    ChatDataset,
    PackedDataset,
    chat_collate_fn,
    collate_fn,
    format_chat,
)
from jabarti_llm.generation import generate, generate_ids
from jabarti_llm.model import (
    GPT,
    FeedForward,
    InputEmbedding,
    MultiHeadAttention,
    TransformerBlock,
)
from jabarti_llm.tokenizer import Tokenizer


__version__ = "0.1.0"

__all__ = [
    "GPT",
    "ChatDataset",
    "FeedForward",
    "GenerationConfig",
    "InputEmbedding",
    "ModelConfig",
    "MultiHeadAttention",
    "PackedDataset",
    "Tokenizer",
    "TransformerBlock",
    "chat_collate_fn",
    "collate_fn",
    "format_chat",
    "generate",
    "generate_ids",
]

