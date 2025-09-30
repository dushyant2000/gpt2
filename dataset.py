import tiktoken
import torch
import random
from torch.utils.data import Dataset

class ShakespeareDataset(Dataset):

    def __init__(self, T):
        self.T = T

        # at init load tokens from disk and store them in memory
        with open('input.txt', 'r') as f:
            text = f.read()
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)
        self.num_chunks = len(self.tokens) // (T + 1)

        print(f"loaded {len(self.tokens)} tokens")
        print(f"number of chunks - {self.num_chunks}")

    def __len__(self):
        return self.num_chunks
    
    def __getitem__(self, idx):
        start = idx*(self.T+1)
        buf = self.tokens[start : start + self.T + 1]
        x = buf[:-1]    # (T, )
        y = buf[1:]     # (T, )
        return x, y