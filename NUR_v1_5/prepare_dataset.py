
import os
import numpy as np
from tqdm import tqdm
from .tokenizer_trainer import NurTokenizerV15

def prepare_data(data_dir="NUR_v1_5/data", output_dir="NUR_v1_5/data"):
    tokenizer = NurTokenizerV15()
    tokenizer_path = "NUR_v1_5/nur_tokenizer_v15.json"
    if os.path.exists(tokenizer_path):
        tokenizer.tokenizer = tokenizer.tokenizer.from_file(tokenizer_path)
    else:
        print("Error: Tokenizer not found. Please run tokenizer_trainer.py first.")
        return

    # Gather all text files
    all_text = ""
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            with open(os.path.join(data_dir, filename), "r", encoding="utf-8") as f:
                all_text += f.read() + "<|endoftext|>"

    print(f"Tokenizing {len(all_text)} characters...")
    ids = tokenizer.tokenizer.encode(all_text).ids
    print(f"Total tokens: {len(ids)}")

    # Save to binary file
    ids_np = np.array(ids, dtype=np.uint16)
    ids_np.tofile(os.path.join(output_dir, "train.bin"))
    print(f"Saved to {os.path.join(output_dir, 'train.bin')}")

if __name__ == "__main__":
    prepare_data()
