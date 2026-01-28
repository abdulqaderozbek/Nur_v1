
from dataclasses import dataclass

@dataclass
class ModelConfig:
    block_size: int = 2048 # Context length
    vocab_size: int = 50304 # GPT-2 vocab_size padded to nearest multiple of 64
    n_layer: int = 32
    n_head: int = 16
    n_embd: int = 1024
    dropout: float = 0.1
    bias: bool = False # True: bias in Linears and LayerNorms

@dataclass
class TrainConfig:
    batch_size: int = 12 # Adjusted for potentially smaller memory on some runs, H200 can handle more
    gradient_accumulation_steps: int = 8
    learning_rate: float = 6e-4
    max_iters: int = 10000
    weight_decay: float = 1e-1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 10

    decay_lr: bool = True
    warmup_iters: int = 1000
    lr_decay_iters: int = 10000
    min_lr: float = 6e-5

    device: str = 'cuda'
    dtype: str = 'bfloat16'
    compile: bool = True
    checkpoint_interval: int = 1000
