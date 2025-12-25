
import os

files = {
    "inference.py": r"""
import torch
from config import ModelConfig
from model import NurV1
from tokenizer import NurTokenizer
import os

# Configuration
possible_checkpoints = [
    'out/ckpt_1500.pt',
    'out/out_ckpt_1500.pt',
    'out/ckpt_best.pt',
    'ckpt_1500.pt'
]

checkpoint_path = None
for path in possible_checkpoints:
    if os.path.exists(path):
        checkpoint_path = path
        break

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load Tokenizer
tokenizer = NurTokenizer()
# Assuming tokenizer.json exists
if os.path.exists("nur_tokenizer.json"):
    tokenizer.load("nur_tokenizer.json")
    print("Tokenizer loaded.")
else:
    print("Tokenizer file not found, this script will fail without a trained tokenizer.")

# Load Model
if checkpoint_path:
    print(f"Loading model from {checkpoint_path}...")
    # Set weights_only=False to allow loading custom classes (ModelConfig)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load config from checkpoint if available, otherwise use default
    if 'model_config' in checkpoint:
        model_config = checkpoint['model_config']
        print("Model configuration loaded from checkpoint.")
    else:
        model_config = ModelConfig()
        print("Warning: Model configuration not found in checkpoint, using default.")
        
    model = NurV1(model_config)
    model.load_state_dict(checkpoint['model'])
    print("Model loaded successfully.")
else:
    print("Checkpoint not found!")
    print(f"Checked paths: {possible_checkpoints}")
    if os.path.exists('out'):
        print("Contents of 'out' directory:")
        print(os.listdir('out'))
    else:
        print("'out' directory does not exist.")
    print("Current directory contents:")
    print(os.listdir('.'))
    exit()

model.to(device)
model.eval()

# Generation function
def generate(prompt, max_new_tokens=200, temperature=0.8, top_k=200):
    # Encode prompt
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        return "Error: Empty input encoded."
        
    x = torch.tensor(input_ids, dtype=torch.long, device=device)[None, ...]

    # Generate
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # if the sequence context is too long, we must crop it at block_size
            idx_cond = x if x.size(1) <= model_config.block_size else x[:, -model_config.block_size:]
            
            # forward the model to get the logits for the index in the sequence
            logits, _ = model(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # apply softmax to convert logits to (normalized) probabilities
            probs = torch.nn.functional.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            x = torch.cat((x, idx_next), dim=1)

    return tokenizer.decode(x[0].tolist())

if __name__ == "__main__":
    print("-" * 50)
    print("NUR_V1 Interface")
    print("Type 'quit' or 'exit' to stop.")
    print("-" * 50)
    
    while True:
        prompt = input("\nEnter prompt: ")
        if prompt.lower() in ['quit', 'exit']:
            break
            
        print("\nGenerating...")
        try:
            generated_text = generate(prompt, max_new_tokens=200, temperature=0.8)
            print("-" * 20 + " Generated Code/Text " + "-" * 20)
            print(generated_text)
            print("-" * 60)
        except Exception as e:
            print(f"Error generating text: {e}")
""",

    "config.py": r"""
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
""",

    "tokenizer.py": r"""
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

class NurTokenizer:
    def __init__(self, vocab_size=50304):
        self.vocab_size = vocab_size
        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tokenizer.decoder = decoders.ByteLevel()
    
    def train(self, files):
        ''' Train the tokenizer on a list of files '''
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=["<|endoftext|>", "<|padding|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        self.tokenizer.train(files, trainer)
        
    def save(self, path):
        self.tokenizer.save(path)
        
    def load(self, path):
        self.tokenizer = Tokenizer.from_file(path)

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)
    
    def get_vocab_size(self):
        return self.tokenizer.get_vocab_size()

if __name__ == "__main__":
    pass
""",
    
    "requirements.txt": r"""
torch
numpy
transformers
datasets
tqdm
tiktoken
""",

    "model.py": r"""
import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from config import ModelConfig

class LayerNorm(nn.Module):
    ''' LayerNorm but with an optional bias. PyTorch doesn't support bias=False '''
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class NurV1(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so disabling it for now
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        '''
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        '''
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optimizations groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)} with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)} with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer
"""
}

# Write files
for filename, content in files.items():
    print(f"Writing {filename}...")
    with open(filename, "w", encoding='utf-8') as f:
        f.write(content.strip())

print("Setup complete! All python files have been recreated.")
