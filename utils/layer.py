from typing import Tuple, List, Union, Optional
import math

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    'Linear', 
    'Embedding', 
    'SinusoidalPositionalEmbedding',
    'RotatoryPositionalEmbedding',
    'BatchNorm1D', 
    'LayerNorm', 
    'RMSNorm', 
    'RNN', 
    'LSTM', 
    'GRU', 
    'MultiheadAttention', 
    'GroupedQueryAttention'
]


class Linear(nn.Module):
    """
    线性层
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_buffer('bias', None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        设置参数为初始状态
        """
        # init.kaiming_uniform_(self.weight, a=math.sqrt(5)) 
        # 与 init.uniform_(self.weight, -bound, bound) 效果相同

        in_features = self.weight.size(-1)
        bound = math.sqrt(1 / in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x 应有 shape (batch_size, in_features)
        y = x @ W.T + B
        """
        x = x @ self.weight.T
        if self.bias is not None:
            x = x + self.bias
        return x
    
class Embedding(nn.Module):
    """ token 编码 """
    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))

        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ x 应有 (num_embeddings, embedding_dim) """
        x = self.weight[x]
        return x

class SinusoidalPositionalEmbedding:
    """ 正弦位置编码 
        PE(pos, 2i)     = sin(pos / 10000 ** (2i / d))
        PE(pos, 2i + 1) = cos(pos / 10000 ** (2i / d))
    """
    def __init__(self, max_length: int, embedding_dim: int) -> None:
        super().__init__()
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.weight = torch.empty(max_length, embedding_dim, requires_grad=False)

        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        # 公式写法
        pos = torch.arange(0, self.max_length)
        theta = 1.0 / torch.pow(10000, torch.arange(0, self.embedding_dim, 2) / self.embedding_dim)
        emb = torch.outer(pos, theta)

        self.weight[:, ::2] = emb.sin()[None, None, :, :]
        self.weight[:, 1::2] = emb.cos()[None, None, :, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ x shape (batch_size, seq_len, n_emb) """
        seq_len = x.size(1)
        assert seq_len <= self.max_length, 'data length should be shorter than max length'
        x += self.weight[:seq_len]
        return x

# class RotatoryPositionalEmbedding:
#     """ 旋转位置编码
#         q, k 在二维子空间内经过旋转矩阵，在做内积时可以得到不同位置 token 间的相对位置关系，以 q 矩阵为例
#             [cos(m * theta), -sin(m * theta)] @ [q0] = [cos(m * theta) * q0 - sin(m * theta) * q1]
#             [sin(m * theta),  cos(m * theta)]   [q1]   [sin(m * theta) * q0 + cos(m * theta) * q1]
            
#         其中：m 代表 token 位置
#              theta 代表角频率，theta = 1.0 / pow(10000, 2i / head_dim)，2i 表示偶数位置
#              q0 与 q1 分别代表偶数位置分量与奇数位置分量
#     """
#     def __init__(self, max_length: int, embedding_dim: int, base: int = 10000) -> None:
#         self.max_length = max_length
#         self.embedding_dim = embedding_dim
#         self.base = base       

#         self.reset_parameters() 
    
#     def reset_parameters(self) -> None:
#         theta = 1.0 / torch.pow(self.base, torch.arange(0, self.embedding_dim, 2).float() / self.embedding_dim)
#         pos = torch.arange(self.max_length).float()
#         emb = torch.outer(pos, theta)  # (max_length, embedding_dim // 2)

#         # (1, 1, seq_len, n_emb // 2) 方便广播
#         self.cos = emb.cos()[None, None, :, :]
#         self.sin = emb.sin()[None, None, :, :]

#     def _apply_rope(self, qk: torch.Tensor) -> torch.Tensor:
#         even, odd = qk[..., ::2], qk[..., 1::2]  # (batch_size, n_head, seq_len, n_emb // 2)
#         # (..., embedding_dim)
#         out = torch.cat([self.cos * even - self.sin * odd, self.sin * even + self.cos * odd], dim=-1)
#         return out
    
#     def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         q = self._apply_rope(q)
#         k = self._apply_rope(k)
#         return q, k

class RotatoryPositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, max_length: int = 1024, device: str = 'cpu', base: int = 10000) -> None:
        super().__init__()
        pos = torch.arange(max_length).float()
        freq_inv = 1.0 / pow(base, torch.arange(0, embedding_dim, 2).float() / embedding_dim)
        emb = torch.outer(pos, freq_inv)
        emb = torch.cat((emb, emb), dim=-1).unsqueeze(0).to(device)

        self.register_buffer('cos', emb.cos())
        self.register_buffer('sin', emb.sin())
    
    def _rotate_half(self, qk: torch.Tensor) -> torch.Tensor:
        x0, x1 = qk.chunk(2, dim=-1)
        return torch.cat((-x1, x0), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_rope = q * self.cos + self._rotate_half(q) * self.sin
        k_rope = k * self.cos + self._rotate_half(k) * self.sin
        return q_rope, k_rope

class BatchNorm1D(nn.Module):
    """ 
    对于 2D 或 3D 的张量中索引为 1 的张量进行批量规范化，训练时计算 gamma 与 beta 权重矩阵与运行均值与方差
    y = (x - mean) / sqrt(var + eps) * gamma + beta
    训练时从当前批中计算均值与方差，并根据动量更新运行均值与方差，推理时使用运行均值与方差
    """
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, track_running_stats: bool = True) -> None:
        super().__init__()
        self.training = True
        self.eps = eps
        self.momentum = momentum
        self.track_running_stats = track_running_stats

        self.gamma = nn.Parameter(torch.empty(num_features))
        self.beta = nn.Parameter(torch.empty(num_features))

        if track_running_stats:
            self.register_buffer('running_mean', torch.empty(num_features))
            self.register_buffer('running_var', torch.empty(num_features))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.beta)
        if self.track_running_stats:
            nn.init.zeros_(self.running_mean)
            nn.init.ones_(self.running_var)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ x 应有 shape (batch_size, n_emb) 或 (batch_size, n_emb, seq_len) """
        assert 2 <= x.dim() <= 3, 'This layer should be used on 2d or 3d tensors'        
        if self.training:
            if x.dim() == 2:
                dim = (0,)
            else:
                dim = (0, 2)
            x_mean = x.mean(dim=dim, keepdim=True)
            x_var = x.var(dim=dim, keepdim=True, unbiased=False)
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * x_mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * x_var
        else:
            x_mean = self.running_mean
            x_var = self.running_var
        
        x = (x - x_mean) / torch.sqrt(x_var + self.eps) * self.gamma + self.beta
        return x

class LayerNorm(nn.Module):
    """ 
    层规范化
    y = (x - mean) / sqrt(var + eps) * gamma + beta
    训练时从当前批中计算均值与方差
    """
    def __init__(self, normalized_shape: Union[Tuple, int], eps: float = 1e-5) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_dim = tuple(range(-len(normalized_shape), 0))
        self.eps = eps

        self.gamma = nn.Parameter(torch.empty(normalized_shape))
        self.beta = nn.Parameter(torch.empty(normalized_shape))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mean = x.mean(dim=self.normalized_dim, keepdim=True)
        x_var = x.var(dim=self.normalized_dim, keepdim=True, unbiased=False)
        
        x = (x - x_mean) * torch.rsqrt(x_var + self.eps) * self.gamma + self.beta
        return x
 
class RMSNorm(nn.Module):
    """ y = x / ((x ** 2).mean() + eps).sqrt() * gamma """
    def __init__(self, normalized_shape: Union[Tuple, int], eps: float = 1e-7) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_dim = tuple(range(-len(normalized_shape), 0))
        self.eps = eps

        self.gamma = nn.Parameter(torch.empty(normalized_shape))

        self.reset_parmaters()

    def reset_parmaters(self) -> None:
        nn.init.ones_(self.gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ x shape (batch_size, ...) """
        x_rms = torch.rsqrt(x.pow(2).mean(dim=self.normalized_dim, keepdim=True) + self.eps)
        x = x * x_rms * self.gamma
        return x

class RNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_layer = Linear(input_size, hidden_size)
        self.hidden_layer = Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, xt: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
        """ xt (batch_size, embedding_dim) 
            ht = tanh(xt * Wi.T + bi + ht * Wh.T + bh)
        """
        ht = F.tanh(self.input_layer(xt) + self.hidden_layer(ht))
        out = self.dropout(ht)
        return out

class RNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [RNNCell(input_size if i == 0 else hidden_size, hidden_size, dropout=dropout) for i in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, hidden_state: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        """ x (batch_size, seq_len, embedding_dim) """
        batch_size, seq_len, _ = x.size()

        if hidden_state is None:
            hidden_state = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]

        outputs = []
        for i in range(seq_len):
            xt = x[:, i, :]
            for layer_idx, layer in enumerate(self.layers):
                ht = layer(xt, hidden_state[layer_idx])
                xt = hidden_state[layer_idx] = ht  # 深层RNN中前一层的隐状态作为下一层的输入
            outputs.append(xt.unsqueeze(1))  # (batch_size, 1, hidden_size)
        return torch.cat(outputs, dim=1)

class LSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_layer = Linear(input_size, 4 * hidden_size)
        self.hidden_layer = Linear(hidden_size, 4 * hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, xt: torch.Tensor, ht: torch.Tensor, ct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ xt (batch_size, embedding_dim)
            it = sigmoid(xt * Wii.T + bii + ht * Whi.T + bhi)  (batch_size, hidden_size)
            ft = sigmoid(xt * Wif.T + bif + ht * Whf + bhf)
            ot = sigmoid(xt * Wio.T + bio + ht * Who + bho)
            gt = tanh(xt * Wig.T + big + ht * Whg.T + bhg)
            ct = ct * ft + it * gt
            ht = tanh(ot * ct)
        """
        gates = self.input_layer(xt) + self.hidden_layer(ht)
        it, ft, ot, gt = gates.chunk(4, dim=-1)
        it = F.sigmoid(it)
        ft = F.sigmoid(ft)
        ot = F.sigmoid(ot)
        gt = F.tanh(gt)
        ct = ct * ft + it * gt
        ht = F.tanh(ot * ct)
        ht = self.dropout(ht)
        return ht, ct
    
class LSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [LSTMCell(input_size if i == 0 else hidden_size, hidden_size, dropout=dropout) for i in range(num_layers)]
        )

    def forward(
        self, 
        x: torch.Tensor, 
        hidden_state: Optional[List[torch.Tensor]] = None, 
        cell_state: Optional[List[torch.Tensor]] = None
    ) -> torch.Tensor:
        """ x (batch_size, seq_len, embedding_dim) """
        batch_size, seq_len, _ = x.size()
        if hidden_state is None:
            hidden_state = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]
        if cell_state is None:
            cell_state = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]
        
        outputs = []
        for i in range(seq_len):
            xt = x[:, i, :]
            for layer_idx, layer in enumerate(self.layers):
                ht, ct = layer(xt, hidden_state[layer_idx], cell_state[layer_idx])
                xt = hidden_state[layer_idx] = ht
                cell_state[layer_idx] = ct
            outputs.append(xt.unsqueeze(1))
        return torch.cat(outputs, dim=1)

class GRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.input_reset_gate = Linear(input_size, hidden_size)
        self.input_update_gate = Linear(input_size, hidden_size)
        self.input_new_gate = Linear(input_size, hidden_size)
        self.hidden_reset_gate = Linear(hidden_size, hidden_size)
        self.hidden_update_gate = Linear(hidden_size, hidden_size)
        self.hidden_new_gate = Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, xt: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
        """ xt (batch_size, hidden_dim) """
        rt = F.sigmoid(self.input_reset_gate(xt) + self.hidden_reset_gate(ht))
        zt = F.sigmoid(self.input_update_gate(xt) + self.hidden_update_gate(ht))
        nt = F.tanh(self.input_new_gate(xt) + rt * self.hidden_new_gate(ht))
        ht = (1 - zt) * nt + zt * ht
        return ht
    
class GRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
            [GRUCell(input_size if i == 0 else hidden_size, hidden_size, dropout=dropout) for i in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, hidden_state: Optional[List[torch.Tensor]]=None) -> torch.Tensor:
        """ x (batch_size, seq_len, embedding_dim) """
        batch_size, seq_len, _ = x.size()
        if hidden_state is None:
            hidden_state = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]

        output = []
        for i in range(seq_len):
            xt = x[:, i, :]
            for layer_idx, layer in enumerate(self.layers):
                ht = layer(xt, hidden_state[layer_idx])
                xt = hidden_state[layer_idx] = ht
            output.append(xt.unsqueeze(1))
        return torch.cat(output, dim=1)

class MultiheadAttention(nn.Module):
    def __init__(self, n_emb: int, n_head: int, dropout: float = 0.1, rope: bool = False) -> None:
        super().__init__()
        assert n_emb % n_head == 0, 'undivisible n_emb by n_head'
        self.head_dim = n_emb // n_head
        self.n_head = n_head
        self.n_emb = n_emb
        self.dropout = nn.Dropout(dropout)

        self.q_proj = Linear(n_emb, n_emb)
        self.k_proj = Linear(n_emb, n_emb)
        self.v_proj = Linear(n_emb, n_emb)
        self.c_proj = Linear(n_emb, n_emb)

        self.k_cache = None
        self.v_cache = None
        self.rope = RotatoryPositionalEmbedding(n_emb) if rope else None

    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        atten_mask: Optional[torch.Tensor] = None, 
        key_padding_mask: Optional[torch.Tensor] = None, 
        is_causal: bool = False,
        use_kv_cache: bool = False
    ) -> torch.Tensor:
        """ qkv shape (batch_size, <= seq_len, n_emb) 

            atten_mask (seq_len, seq_len): 注意力 mask，被 mask 的地方应为 0
            key_padding_mask (seq_len, seq_len): 填充部分的 mask，被 mask 的地方应为 1
            is_causal: 如果为 True，注意力 mask 变为下三角掩码
        """
        B, T, C = q.size()
        assert C == self.n_emb, 'unmatched n_emb with channels/features: %d, %d' % (self.n_emb, C)
        assert T <= self.rope.cos.size(-2), 'longer context length for RoPE is needed'

        if use_kv_cache and self.eval():
            if self.k_cache is None:
                q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
            else:
                q = torch.cat((torch.zeros(B, T - 1, C), self.q_proj(q[:, -1, :])), dim=-1)
                k = torch.cat((self.k_cache, self.k_proj(k[:, -1, :])), dim=-1)
                v = torch.cat((self.v_cache, self.v_proj(v[:, -1, :])), dim=-1)
            self.k_cache = k
            self.v_cache = v
        else:
            q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        
        if self.rope is not None:
            q, k = self.rope(q, k)

        # (B, n_head, T, sg_n_emb)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # (B, n_head, T, T)
        attention_score = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        mask = atten_mask
        if is_causal:
            mask = torch.tril(torch.ones(T, T))  # (Tq, Tk)
        if key_padding_mask is not None:
            if mask is None:
                mask = 1 - key_padding_mask
            else:
                mask += 1 - key_padding_mask

        if mask is not None:
            attention_score.masked_fill_(mask == 0, float('-inf'))
        attention_weight = F.softmax(attention_score, dim=-1)
        attention_weight = self.dropout(attention_weight)

        # (B, n_head, T, sg_n_emb)
        out = attention_weight @ v

        # (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(out)
        return out

class GroupedQueryAttention(nn.Module):
    """ 分组查询注意力，多个 q 头共享 kv ，降低显存占用和推理开销 """
    def __init__(self, n_emb: int, n_head: int, n_kvhead_per_group: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert n_emb % n_head == 0, 'undivisible n_emb by n_head'
        assert n_head % n_kvhead_per_group == 0, 'undivisible n_head by n_kvhead_per_group'
        self.n_emb = n_emb
        self.n_head = n_head
        self.head_dim = n_emb // n_head
        self.n_kvhead_per_group = n_kvhead_per_group
        self.dropout = nn.Dropout(dropout)

        self.q_proj = Linear(n_emb, n_emb)
        self.k_proj = Linear(n_emb, n_kvhead_per_group * self.head_dim)
        self.v_proj = Linear(n_emb, n_kvhead_per_group * self.head_dim)
        self.c_proj = Linear(n_emb, n_emb)
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        atten_mask: Optional[torch.Tensor] = None, 
        key_padding_mask: Optional[torch.Tensor] = None, 
        is_causal: bool = False
    ) -> torch.Tensor:
        """
        x shape (batch_size, seq_len, n_emb)
        """
        B, T, C = q.size()
        assert C == self.n_emb, 'unmatched n_emb with channels/features: %d, %d' % (self.n_emb, C)

        q = self.q_proj(q).view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = self.k_proj(k).view(B, T, self.n_kvhead_per_group, self.head_dim).transpose(1, 2)  # (B, n_kv, T, head_dim)
        v = self.v_proj(v).view(B, T, self.n_kvhead_per_group, self.head_dim).transpose(1, 2)  # (B, n_kv, T, head_dim)

        # 需要对 kv 第一个维度进行 repeat
        k = k.repeat_interleave(self.n_head // self.n_kvhead_per_group, dim=1)  # (B, n_head, T, head_dim)
        v = v.repeat_interleave(self.n_head // self.n_kvhead_per_group, dim=1)  # (B, n_head, T, head_dim)

        attention_score = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)  # (B, n_head, T, T)
        
        mask = atten_mask
        if is_causal:
            mask = torch.tril(torch.ones(T, T))  # (Tq, Tk)
        if key_padding_mask is not None:
            if mask is None:
                mask = 1 - key_padding_mask
            else:
                mask += 1 - key_padding_mask

        if mask is not None:
            attention_score.masked_fill_(mask == 0, float('-inf'))
        attention_weight = F.softmax(attention_score, dim=-1)
        attention_weight = self.dropout(attention_weight)

        out = attention_score @ v  # (B, n_head, T, head_dim)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(out)
        return out
