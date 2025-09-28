import tiktoken
import torch
import random

class DataLoaderLite:

    def __init__(self, B, T):
        self.B = B
        self.T = T

        # at init load tokens from disk and store them in memory
        with open('input.txt', 'r') as f:
            text = f.read()
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)

        print(f"loaded {len(self.tokens)} tokens")
        print(f"1 epoch = {len(self.tokens) // (B*T)} batches")

    def next_batch(self):
        total_chunks = int(self.tokens.size(-1) / (self.B * self.T))
        chunk_idx = random.randint(1, total_chunks)
        buf = self.tokens[(chunk_idx-1)*self.B*self.T : (chunk_idx*self.B*self.T) + 1]
        x = buf[:-1].view(self.B, self.T)
        y = buf[1:].view(self.B, self.T)
        return x, y