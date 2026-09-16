from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 10000
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 2048
    max_seq_len: int = 1024
    dropout: float = 0.1
    tie_weights: bool = True
    use_pos_emb: bool = True  # bonus ablation: set False to remove positional embeddings entirely
