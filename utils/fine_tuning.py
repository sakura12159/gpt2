import torch
from torch import nn

__all__ = ['LinearLoRA']


class LinearLoRA(nn.Module):
    """ 低秩微调线性层 
        W' = W + B @ A 
        shape (out_features, in_features) = (out_features, in_features) + (out_features, r) @ (r, in_features) 
    """
    def __init__(self, linear: nn.Linear, rank: int, alpha: int, dropout: float = 0.1) -> None:
        super().__init__()
        out_features, in_features = linear.weight.shape

        self.linear = linear
        self.a = nn.Parameter(torch.empty(rank, in_features))
        self.b = nn.Parameter(torch.empty(out_features, rank))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.a, std=0.01)
        nn.init.zeros_(self.b)
        self.linear.weight.require_grad = False
        self.linear.bias.require_grad = False

    def merge(self) -> None:
        self.linear.weight.data += self.scaling * self.b @ self.a
    
    def unmerge(self) -> None:
        self.linear.weight.data -= self.scaling * self.b @ self.a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = x @ W.T + x @ A.T @ B.T
        #   = (..., in_features) @ (out_features, in_features).T +  (..., in_features) @ (r, in_features).T @ (out_features, r).T
        #   = (..., in_features) @ (in_features, out_features) + (..., in_features) @ (in_features, r) @ (r, out_features)
        #   = (..., out_features) + (..., out_features)
        x = self.linear(x) + self.scaling * (x @ self.a.T @ self.b.T)
        x = self.dropout(x)
        return x
