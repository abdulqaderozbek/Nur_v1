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
