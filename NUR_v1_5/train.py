
import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from .model import NURv1_5
from .config import ModelConfig, TrainConfig
from .tokenizer_trainer import NurTokenizerV15

# Training Setup
def train():
    config = ModelConfig()
    tconf = TrainConfig()

    # Initialize tokenizer and get vocab size
    tokenizer = NurTokenizerV15()
    tokenizer_path = "NUR_v1_5/nur_tokenizer_v15.json"
    if os.path.exists(tokenizer_path):
        tokenizer.tokenizer = tokenizer.tokenizer.from_file(tokenizer_path)
    config.vocab_size = tokenizer.tokenizer.get_vocab_size()
    print(f"Vocab size: {config.vocab_size}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = tconf.dtype if device == 'cuda' else 'float32'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device == 'cpu' else torch.amp.autocast(device_type=device, dtype=ptdtype)

    # Data loading
    data_path = os.path.join("NUR_v1_5/data", "train.bin")
    if os.path.exists(data_path):
        data = np.fromfile(data_path, dtype=np.uint16)
        print(f"Loaded {len(data)} tokens from {data_path}")
    else:
        data = None
        print("Warning: train.bin not found, using random data for training.")

    def get_batch(split):
        if data is not None:
            ix = torch.randint(len(data) - config.block_size, (tconf.batch_size,))
            x = torch.stack([torch.from_numpy((data[i:i+config.block_size]).astype(np.int64)) for i in ix])
            y = torch.stack([torch.from_numpy((data[i+1:i+1+config.block_size]).astype(np.int64)) for i in ix])
        else:
            ix = torch.randint(config.vocab_size, (tconf.batch_size, config.block_size))
            x = ix
            y = torch.roll(ix, -1, dims=1)
            y[:, -1] = -1

        x, y = x.to(device), y.to(device)
        return x, y

    # Model init
    model = NURv1_5(config)
    model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=tconf.learning_rate, betas=(tconf.beta1, tconf.beta2))

    if tconf.compile and device == 'cuda':
        print("Compiling model...")
        model = torch.compile(model)

    print("Starting training loop...")
    for iter in range(tconf.max_iters):
        t0 = time.time()

        # Batch
        X, Y = get_batch('train')

        # Forward/Backward
        with ctx:
            logits, loss = model(X, Y)

        loss.backward()

        if tconf.grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tconf.grad_clip)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0

        if iter % tconf.log_interval == 0:
            print(f"iter {iter}: loss {loss.item():.4f}, time {dt*1000:.2f}ms")

        if iter > 0 and iter % tconf.checkpoint_interval == 0:
            print(f"Saving checkpoint at iter {iter}")
            ckpt = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'model_config': config,
                'iter': iter,
            }
            torch.save(ckpt, f"NUR_v1_5/ckpt_{iter}.pt")

        if iter >= 10: # Stop early for demo
            print("Demo training completed.")
            break

if __name__ == "__main__":
    train()
