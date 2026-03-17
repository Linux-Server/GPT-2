from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F

@dataclass
class GPTConfig:
    block_size:int = 256 ## context size/ context length
    vocab_size:int = 65 # vocab size 
    n_layer:int = 6 ## layers
    n_head:int = 6 # heads
    n_embed:int= 348 ## hidden dim / embedding dimension / hidden state


class CausalSelfAttn(nn.Module):
    pass

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embed, 4 * config.n_embed)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear( 4 * config.n_embed, config.n_embed)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embed)
        self.attn = CausalSelfAttn(config)
        self.ln_2 = nn.LayerNorm(config.n_embed)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x



class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            {
                "wte" : nn.Embedding(config.vocab_size, config.n_embed),
                "wpe" : nn.Embedding(config.block_size,  config.n_embed),
                "h" : nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                "ln" : nn.LayerNorm(config.n_embed)
            }
        )
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
