from typing import Tuple, List, Dict
from itertools import pairwise
from collections import Counter

import torch
from torch import nn, optim

__all__ = [
    'get_device', 
    'set_seed', 
    'count_parameters', 
    'save_checkpoint',
    'load_checkpoint',
    'save_compiled_model_statedict',
    'load_compiled_model_statedict',
    'BPETokenizer'
]


def get_device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def count_parameters(model: nn.Module) -> int:
    return sum(p.nelement() for p in model.parameters())

def save_checkpoint(path: str, model: nn.Module, optimizer: optim.Optimizer, **kwargs) -> None:
    torch.save(dict(
        model_state_dict=model.state_dict,
        optimizer_state_dict=optimizer.state_dict,
        **kwargs
    ), path)

def load_checkpoint(path: str, model: nn.Module, optimizer: optim.Optimizer) -> Dict:
    ckpt = torch.load(path)
    model.load_state_dict(ckpt['model_checkpoint'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    del ckpt['model_checkpoint'], ckpt['optimizer_state_dict']
    return ckpt

def save_compiled_model_statedict(model: object, path: str) -> None:
    torch.save(model._orig_mod.state_dict(), path)

def load_compiled_model_statedict(path: str) -> Dict:
    new_sd = {}
    sd = torch.load(path)
    for k, v in sd.items():
        new_sd[k[10:]] = v
    return new_sd

class BPETokenizer:
    def __init__(self) -> None:
        self.vocab = {}

    def _train(self, tokens: List, replace: int) -> List[int]:
        """
        byte-pair encoding
        递归寻找频率最高的字节对，用另一字符代替改字符对，替换次数为超参数
        """
        cnt = Counter(((x, y) for x, y in pairwise(tokens)))
        mx_pairs = max(cnt, key=cnt.get)
        self.vocab[mx_pairs] = replace
        print(f'{mx_pairs} -> {replace}, replace {cnt[mx_pairs]} pairs')

        n = len(tokens)
        new_tokens = []
        l, r = mx_pairs
        p = 0
        while p < n:
            if p < n - 1 and tokens[p] == l and tokens[p + 1] == r:
                new_tokens.append(replace)
                p += 1
            else:
                new_tokens.append(tokens[p])
            p += 1
        return new_tokens
    
    def train(self, text: str, vocab_size: int) -> None:
        """ 训练分词器，合并 vocab_size - 256 次 """
        tokens = list(text.encode('utf-8'))
        n_epoch = vocab_size - 256
        for epoch in range(n_epoch):
            tokens = self._train(tokens, epoch + 256)
    
    def decode(self, tokens: List) -> str:
        """
        从 tokens 解码为字符串
        ec: List[int]
        """
        tmp = {i: bytes([i]) for i in range(256)}
        for (l, r), b in self.vocab.items():
            tmp[b] = tmp[l] + tmp[r]
        
        tokens = b''.join(tmp[b] for b in tokens)
        out = tokens.decode('utf-8', errors='replace')
        return out

    def encode(self, s: str) -> List:
        """
        将字符串编码为 tokens
        返回 List[int]
        """
        tokens = list(s.encode('utf-8'))
        while len(tokens) >= 2:
            cnt = Counter(((x, y) for x, y in pairwise(tokens)))
            pair = min(cnt, key=lambda k: self.vocab.get(k, float('inf')))  # 按 replace 的字节大小顺序获得此时应该合并的字节对
            if pair not in self.vocab:
                break

            n = len(tokens)
            new_tokens = []
            l, r = pair
            p = 0
            while p < n:
                if p < n - 1 and tokens[p] == l and tokens[p + 1] == r:
                    new_tokens.append(self.vocab[pair])
                    p += 1
                else:
                    new_tokens.append(tokens[p])
                p += 1
            tokens = new_tokens
        return tokens
