import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import tensor
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self, 
            num_emb, 
            head_size, 
            causal_attn_flag=False, 
            use_rope=False,
        ):
        super().__init__()
        self.key_query_value = nn.Linear(num_emb, head_size * 3)
        
        self.head_size = head_size

    def forward(self, x: tensor):
        key_query_value = self.key_query_value(x)

        query = key_query_value[:, :, :self.head_size]
        keys = key_query_value[:, :, self.head_size: 2*self.head_size]
        value = key_query_value[:, :, 2*self.head_size:]
        
        B, T, C = query.shape
        b1, t1, c1 = keys.shape
        
        attn = F.scaled_dot_product_attention(query,keys,value)
        return attn


class multiAttention(nn.Module):
    def __init__(self, 
            num_heads, 
            head_size, 
            num_emb, 
        ):
        super().__init__()
        self.attention = nn.ModuleList(
            [Attention(num_emb=num_emb, 
                    head_size=head_size, 
                ) for _ in range(num_heads)]
        )
        self.linear = nn.Linear(num_heads * head_size, num_emb)
        self.relu = nn.ReLU()
        self.layernorm = nn.LayerNorm(num_emb)

    def forward(self, x):
        x1 = self.layernorm(x)
        x1 = torch.cat([block(x1) for block in self.attention], -1)
        x1 = x + self.linear(x1)
        return x1



class MultiHeadAttentionOpt(nn.Module):
    """
    Single linear layer for all the QKV computations
    across all the heads. This is done to avoid multiple 
    fp16 copies of the input for each linear layer
    created by autocast training.
    """
    def __init__(self, 
            num_heads, 
            head_size, 
            num_emb, 
        ):
        super().__init__()
        self.qkv_all_heads = nn.Linear(num_emb, num_heads * head_size * 3)
        self.linear = nn.Linear(num_heads * head_size, num_emb)
        self.relu = nn.ReLU()
        self.layernorm = nn.LayerNorm(num_emb)
        self.head_size = head_size
        self.num_heads = num_heads

    def forward(self, x):
        x1 = self.layernorm(x)

        qkv_all_heads = self.qkv_all_heads(x1)
        b, t, c = qkv_all_heads.shape
        qkv_all_heads = qkv_all_heads.view(b, t, self.num_heads, -1).permute(0, 2, 1, 3)

        query_all_heads = qkv_all_heads[:, :, :, :self.head_size]
        key_all_heads = qkv_all_heads[:, :, :, self.head_size: 2*self.head_size]
        value_all_heads = qkv_all_heads[:, :, :, 2*self.head_size:]
            
        attn = F.scaled_dot_product_attention(query_all_heads,key_all_heads,value_all_heads)
    
        x1 = x + self.linear(attn.reshape(b, t, self.num_heads * self.head_size))
        return x1

class FeedForward(nn.Module):
    def __init__(self, num_emb):
        super().__init__()
        self.layernorm = nn.LayerNorm(num_emb)
        self.block = nn.Sequential(
            nn.Linear(num_emb, num_emb * 4),
            nn.ReLU(),
            nn.Linear(num_emb * 4, num_emb),
        )

    def forward(self, x):
        out = self.layernorm(x)
        out = self.block(out)
        return x + out


class Block(nn.Module):
    def __init__(self, 
            num_heads, 
            head_size, 
            num_emb, 
        ):
        super().__init__()        
        self.mha = MultiHeadAttentionOpt(num_heads, 
                        head_size, 
                        num_emb, 
                    )
        self.linear = FeedForward(num_emb)

    def forward(self, x):
        x1 = self.mha(x)
        out = self.linear(x1)
        return out