import torch

__all__ = ['sigmoid', 'softmax', 'cross_entropy']


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1.0 / (1 + (-x).exp())

def softmax(x: torch.Tensor, dim: int=-1) -> torch.Tensor:
    """ 减去最大值的 safe_softmax """
    x_exp = (x - x.max(dim=dim, keepdim=True).values).exp()
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

def cross_entropy(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """ 交叉损失熵 
        y_pred shape (batch_size, num_classes)
        y_true shape (batch_size, )
    """
    pred_probs = softmax(y_pred)
    true_probs = pred_probs[range(len(y_pred)), y_true]
    return -true_probs.log()
