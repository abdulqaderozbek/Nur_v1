from dataclasses import dataclass

@dataclass
class ModelConfig:
    block_size: int = 2048 # Context length
    vocab_size: int = 50304 # GPT-2 vocab_size (50257) padded to nearest multiple of 64 for efficiency
    n_layer: int = 32
    n_head: int = 16
    n_embd: int = 1024
    dropout: float = 0.1
    bias: bool = False # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better for new models.

# Training configuration
@dataclass
class TrainConfig:
    # H200 Turbo Sprint: Maximize learning in 2 hours
    batch_size: int = 32 # H200 memory allows this easily
    gradient_accumulation_steps: int = 4 # Total batch size = 128
    
    learning_rate: float = 8e-4 # More aggressive for short duration
    max_iters: int = 15000 # Enough for 2 hours on H200
    weight_decay: float = 1e-1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    # Evaluation and logging
    eval_interval: int = 200
    eval_iters: int = 20
    log_interval: int = 10
    
    # Learning rate schedule (Fast Warmup)
    decay_lr: bool = True
    warmup_iters: int = 200 
    lr_decay_iters: int = 15000 
    min_lr: float = 8e-5
    
    # H200 / A100 specific settings
    device: str = 'cuda'
    dtype: str = 'bfloat16' 
    compile: bool = True 
    checkpoint_interval: int = 500 # Save more often to not lose progress
