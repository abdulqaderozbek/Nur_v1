import os
import time
import math
import torch
import numpy as np
from torch.utils.data import DataLoader

from config import ModelConfig, TrainConfig
from model import NurV1
from dataset import TextDataset

# -----------------------------------------------------------------------------
# Setup
config = TrainConfig()
model_config = ModelConfig()

# Create 'out' directory
os.makedirs('out', exist_ok=True)

torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in config.device else 'cpu'
device = torch.device(config.device)

# Mixed Precision settings
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# -----------------------------------------------------------------------------
# Data Loader Setup
train_data_path = 'data/train.bin'
val_data_path = 'data/val.bin'

if not os.path.exists(train_data_path):
    raise FileNotFoundError(f"Training data not found at {train_data_path}")

train_dataset = TextDataset(train_data_path, model_config.block_size)
train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=4, pin_memory=True)

val_loader = None
if os.path.exists(val_data_path):
    val_dataset = TextDataset(val_data_path, model_config.block_size)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=4, pin_memory=True)

# -----------------------------------------------------------------------------
# Model Initialization
print("Initializing model...")
model = NurV1(model_config)
model.to(device)

# Compile model (PyTorch 2.0+)
if config.compile:
    print("Compiling model (A100 optimization active)...")
    unoptimized_model = model
    model = torch.compile(model)
else:
    unoptimized_model = model

# Optimizer
optimizer = unoptimized_model.configure_optimizers(config.weight_decay, config.learning_rate, (config.beta1, config.beta2), device_type)

# Scaler (for float16)
scaler = torch.amp.GradScaler('cuda', enabled=(config.dtype == 'float16'))

# -----------------------------------------------------------------------------
# LR Scheduler (Cosine with Warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > config.lr_decay_iters:
        return config.min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)

# Evaluation function
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split, loader in [('train', train_loader), ('val', val_loader)]:
        if loader is None: continue
        losses = torch.zeros(config.eval_iters)
        loader_iter = iter(loader)
        for k in range(config.eval_iters):
            try:
                X, Y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader)
                X, Y = next(loader_iter)
            X, Y = X.to(device), Y.to(device)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# -----------------------------------------------------------------------------
# Training Loop
iter_num = 0
best_val_loss = 1e9
t0 = time.time()

train_iter = iter(train_loader)

print(f"Starting Nur_V1 training on {device}...")

while iter_num < config.max_iters:

    # Determine learning rate
    lr = get_lr(iter_num) if config.decay_lr else config.learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Evaluation
    if iter_num % config.eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses.get('val', 0):.4f}")
        if 'val' in losses and losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            # Save best model
            checkpoint = {
                'model': unoptimized_model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'model_config': model_config,
                'iter_num': iter_num,
                'val_loss': best_val_loss,
            }
            torch.save(checkpoint, os.path.join('out', 'ckpt_best.pt'))

    # Forward/Backward with Gradient Accumulation
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0
    
    for micro_step in range(config.gradient_accumulation_steps):
        try:
            X, Y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            X, Y = next(train_iter)
            
        X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
        
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / config.gradient_accumulation_steps # Scale loss
        
        accum_loss += loss.item()
        scaler.scale(loss).backward()
    
    # Clip grads
    if config.grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    
    # Step
    scaler.step(optimizer)
    scaler.update()

    # Log Progress
    if iter_num % config.log_interval == 0:
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        # Estimated tokens per second
        tokens_per_sec = (config.batch_size * config.gradient_accumulation_steps * model_config.block_size) / dt
        print(f"iter {iter_num}: loss {accum_loss:.4f}, lr {lr:.2e}, time {dt*1000:.2f}ms, tok/s {tokens_per_sec:.0f}")

    # Periodic Checkpoint
    if iter_num > 0 and iter_num % config.checkpoint_interval == 0:
        print(f"Saving checkpoint to out/ckpt_{iter_num}.pt")
        checkpoint = {
            'model': unoptimized_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'model_config': model_config,
            'iter_num': iter_num,
        }
        torch.save(checkpoint, os.path.join('out', f'ckpt_{iter_num}.pt'))

    iter_num += 1

print("Training finished! Model saved to 'out/' directory.")
