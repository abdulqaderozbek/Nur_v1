import torch
from torch.utils.data import Dataset
import numpy as np
import os

class TextDataset(Dataset):
    def __init__(self, data_path, block_size):
        self.block_size = block_size
        
        # We assume data is already tokenized and saved as memory-mapped numpy array for efficiency
        # If raw text, one would need to tokenize it first.
        # This implementation expects a binary file of uint16 or uint32 tokens.
        
        if not os.path.exists(data_path):
            print(f"Data file {data_path} not found. Creating dummy data for testing.")
            # For testing purposes allow running without real data
            self.data = np.random.randint(0, 50257, (100000,), dtype=np.uint16)
        else:
            self.data = np.memmap(data_path, dtype=np.uint16, mode='r')
            
        print(f"Loaded dataset with {len(self.data)} tokens.")

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Retrieve a chunk of data
        chunk = self.data[idx:idx + self.block_size + 1]
        
        # In case we hit the end of the buffer (rare with big data and random sampling, but possible)
        if len(chunk) < self.block_size + 1:
             chunk = self.data[:self.block_size + 1] # Wrap around or just take from start

        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y
