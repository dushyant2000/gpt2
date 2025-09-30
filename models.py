import torch
import math
import torch.nn as nn
from dataclasses import dataclass
from torch.nn import functional as F

@dataclass # decorator generates boilerplate code for classes that are mainly used to hold data
class GPTConfig:
    block_size: int = 1024      # max sequence length
    vocab_size: int = 50257     # vocabulary size
    n_layers: int = 12          # number of block/hidden layers
    n_heads: int = 12           # number of heads in attention
    n_embd: int = 768           # embedding dimension
    use_rope: bool = True       # Use Rotary Positional Encoding

def precompute_rotary_emb(dim, max_seq_len):
    i = torch.arange(0, dim // 2, dtype=torch.float32)
    theta_i = 10000 ** (-2 * i / dim)
    t = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
    cos = torch.cos(t * theta_i)
    sin = torch.sin(t * theta_i)
    rope_cache = torch.stack([cos, sin], dim=-1)
    return rope_cache

def apply_rotary_emb(x, rope_cache):
    seq_len, dim = x.shape[-2], x.shape[-1]
    truncated_rope_cache = rope_cache[:seq_len, :, :]

    rotated_x_comp = torch.view_as_complex(x.reshape(*x.shape[:-1], dim//2, 2)) * torch.view_as_complex(truncated_rope_cache)
    rotated_x = torch.view_as_real(rotated_x_comp).reshape(x.shape)

    return rotated_x

class MultiHeadAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config
        assert self.config.n_embd % self.config.n_heads == 0
        # c_attn -> key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # c_proj -> output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        if config.use_rope:
            assert (config.n_embd % config.n_heads) % 2 == 0
            rope_cache = precompute_rotary_emb(config.n_embd, config.block_size)
            self.register_buffer("rope_cache", rope_cache)

        # not really a "bias", more of a mask (attention mask), but following the OpenAI/HF naming though
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # (B, T, n_embd)
        hs = C // self.config.n_heads   # head_size, basically we are sending chunks of embeddings to each attention head
        
        # calculate key, query, value for all heads in batch and move head dim forward to be the batch dim
        # nh is number of heads, hs is head size, C (number of channels) = nh * hs
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        kqv = self.c_attn(x)    # (B, T, 3 * n_embd)
        k, q, v = kqv.split(self.config.n_embd, dim=2)  # (B, T, C)

        if self.config.use_rope:
            k = apply_rotary_emb(k, self.rope_cache)
            q = apply_rotary_emb(q, self.rope_cache)
        
        k = k.view(B, T, self.config.n_heads, hs).transpose(1, 2)    # (B, nh, T, hs)
        q = q.view(B, T, self.config.n_heads, hs).transpose(1, 2)    # (B, nh, T, hs)
        v = v.view(B, T, self.config.n_heads, hs).transpose(1, 2)    # (B, nh, T, hs)
        
        # each cell of attn matrix denotes how much attention should be paid between those tokens
        # attention (materializes the large (T, T) matrix for all queries and keys)
        attn = (q @ k.transpose(-1, -2))/ (math.sqrt(k.size(-1))) # (B, nh, T, hs) x (B, nh, hs, T) => (B, nh, T, T)
        attn = attn.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf')) # (B, nh, T, T)
        attn = F.softmax(attn, dim=-1)
        out = attn @ v # (B, nh, T, T) x (B, nh, T, hs) => (B, nh, T, hs)

        # scaled_dot_product_attention (flash attention) method
        # it implements the above 4 lines of code only but efficiently
        # above 4 lines of code is missed by torch.compile()
        # this never writes TxT matrix in HBM (High Bandwidth Memory in GPU)
        # so basically we are saving on HBM read/write in flash attention
        # out = F.scaled_dot_product_attention(q, k, v, is_causal=True) # flash attention (B, nh, T, hs)

        # re-assemble all head outputs side by side
        out = out.transpose(1, 2).contiguous().view(B, T, C)    # (B, T, C)
        proj = self.c_proj(out) # (B, T, C)
        return proj

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.c_fc = nn.Linear(self.config.n_embd, 4 * self.config.n_embd, bias=True)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * self.config.n_embd, self.config.n_embd, bias=True)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        # x -> (B, T, C)
        x = self.c_fc(x)    # (B, T, 4 * C)
        x = self.gelu(x)    # (B, T, 4 * C)
        x = self.c_proj(x)  # (B, T, C)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.ln_1 = nn.LayerNorm(self.config.n_embd)
        self.attn = MultiHeadAttention(self.config)
        self.ln_2 = nn.LayerNorm(self.config.n_embd)
        self.mlp = MLP(self.config)

    # kind of like map reduce implementation
    # attention is where they gather information
    # mlp is where they process this information
    # Map: break input into key-value pairs
    # Reduce: Aggregate those values by key
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))     # tokens "communicate" with each other at this layer, attention is an aggregation layer, pooling layer, a reduce operation
        x = x + self.mlp(self.ln_2(x))      # every token is processed individually, so mlp is like a map function
        return x

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),   # lookup table that maps discrete indices (token IDs) to continuous vectors by converting them into one hot vectors first
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(self.config) for _ in range(self.config.n_layers)]),  # this layer is just enriching each token embeddings so that it has contextual info also
            ln_f = nn.LayerNorm(self.config.n_embd)
        ))

        self.lm_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)

        # weight sharing scheme
        self.transformer.wte.weight = self.lm_head.weight

        # init params
        self.apply(self.__init__weights)

    def __init__weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, targets):
         # x -> (B, T)
        B, T = x.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        
        x_tok = self.transformer.wte(x) # token embeddings (B, T, n_embd)
        if self.config.use_rope:
            x = x_tok           # (B, T, n_embd)
        else:
            pos = torch.arange(0, T, dtype=torch.long, device=x.device)
            x_pos = self.transformer.wpe(pos)   # position embeddings (T, n_embd)
            x = x_tok + x_pos  # (B, T, n_embd) -> adding pos emb could also pollute token emb/semantic info
        
        for block in self.transformer.h:
            x = block(x)    # B, T, n_embd
        x = self.transformer.ln_f(x)    # B, T, n_embd
        logits = self.lm_head(x)    # B, T, vocab_size
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))   # target.view(-1) flattens all the dimensions into one
        return logits, loss



