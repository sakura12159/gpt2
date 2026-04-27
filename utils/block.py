from typing import Callable, Optional
from functools import partial

import torch
from torch import nn

from .layer import Linear, LayerNorm, MultiheadAttention

__all__ = ['TransformerEncoderLayer', 'TransformerDecoderLayer', 'MLP']


class MLP(nn.Module):
    """ 两层 mlp，用于 ffn """
    def __init__(self, d_model: int, hidden_dim: int, act_fn: Callable = nn.ReLU, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj_up = Linear(d_model, hidden_dim)
        self.act_fn = act_fn()
        self.c_proj = Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_up(x)
        x = self.act_fn(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x
    
class TransformerEncoderLayer(nn.Module):
    def __init__(
        self, 
        n_emb: int, 
        n_head: int, 
        ffn_dim: int, 
        dropout: float = 0.1, 
        act_fn: Callable = nn.SiLU,
        norm_layer: Callable = LayerNorm,
        eps: float = 1e-5,
        norm_first: bool = False
    ) -> None:
        super().__init__()
        self.self_atten = MultiheadAttention(n_emb=n_emb, n_head=n_head, dropout=dropout)
        self.ffn = MLP(n_emb, ffn_dim, act_fn=act_fn, dropout=dropout)
        self.ln1 = norm_layer(n_emb, eps=eps)
        self.ln2 = norm_layer(n_emb, eps=eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm_first = norm_first

    def _sa_block(
        self, 
        x: torch.Tensor, 
        atten_mask: Optional[torch.Tensor], 
        key_padding_mask: Optional[torch.Tensor], 
        is_causal: bool
    ) -> torch.Tensor:
        """ 自注意力模块 """
        x = self.self_atten(x, x, x, atten_mask, key_padding_mask, is_causal)
        x = self.dropout1(x)
        return x

    def _ffn_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn(x)
        x = self.dropout2(x)
        return x
    
    def forward(
        self, 
        src: torch.Tensor, 
        src_mask: Optional[torch.Tensor] = None, 
        src_key_padding_mask: Optional[torch.Tensor] = None, 
        is_causal: bool = False
    ) -> torch.Tensor:
        x = src
        if self.norm_first:
            x = x + self._sa_block(self.ln1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ffn_block(self.ln2(x))
        else:
            x = self.ln1(x + self._sa_block(x, src_mask, src_key_padding_mask, is_causal))
            x = self.ln2(x + self._ffn_block(x))
        return x
    
class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        n_emb: int, 
        n_head: int, 
        ffn_dim: int, 
        dropout: float = 0.1, 
        act_fn: Callable = nn.SiLU,
        norm_layer: Callable = LayerNorm,
        eps: float = 1e-5,
        norm_first: bool = False
    ) -> None:
        super().__init__()
        self.self_atten = MultiheadAttention(n_emb=n_emb, n_head=n_head, dropout=dropout)
        self.cross_atten = MultiheadAttention(n_emb=n_emb, n_head=n_head, dropout=dropout)
        self.ffn = MLP(n_emb, ffn_dim, act_fn=act_fn, dropout=dropout)
        self.ln1 = norm_layer(n_emb, eps=eps)
        self.ln2 = norm_layer(n_emb, eps=eps)
        self.ln3 = norm_layer(n_emb, eps=eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm_first = norm_first
    
    def _sa_block(
        self, 
        x: torch.Tensor, 
        atten_mask: Optional[torch.Tensor], 
        key_padding_mask: Optional[torch.Tensor], 
        is_causal: bool
    ) -> torch.Tensor:
        x = self.self_atten(x, x, x, atten_mask, key_padding_mask, is_causal)
        x = self.dropout1(x)
        return x

    def _csa_block(
        self, 
        x: torch.Tensor, 
        mem: Optional[torch.Tensor], 
        atten_mask: Optional[torch.Tensor], 
        key_padding_mask: Optional[torch.Tensor], 
        is_causal: bool
    ) -> torch.Tensor:
        x = self.cross_atten(x, mem, mem, atten_mask, key_padding_mask, is_causal)
        x = self.dropout2(x)
        return x

    def _ffn_block(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn(x)
        x = self.dropout3(x)
        return x

    def forward(
        self, 
        tgt: torch.Tensor,
        mem: torch.Tensor,
        tgt_atten_mask: Optional[torch.Tensor] = None,
        mem_atten_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        mem_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_casual: bool = False,
        mem_is_casual: bool = False
    ) -> torch.Tensor:
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(self.ln1(x), tgt_atten_mask, tgt_key_padding_mask, tgt_is_casual)
            x = x + self._csa_block(self.ln2(x), mem, mem_atten_mask, mem_key_padding_mask, mem_is_casual)
            x = x + self._ffn_block(self.ln3(x))
        else:
            x = self.ln1(x + self._sa_block(x, tgt_atten_mask, tgt_key_padding_mask, tgt_is_casual))
            x = self.ln2(x + self._csa_block(x, mem, mem_atten_mask, mem_key_padding_mask, mem_is_casual))
            x = self.ln3(x + self._ffn_block(x))
        return x
