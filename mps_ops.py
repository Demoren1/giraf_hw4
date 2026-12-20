import torch
from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def depthwise(hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs):
    width = weight.size(1)
    length = hidden_states.size(-1)
    x = F.pad(hidden_states, (dilation * (width - 1), 0)).float()
    result = x[..., :length] * weight[:, :1].float()
    for i in range(1, width):
        start = i * dilation
        result = torch.addcmul(
            result, x[..., start : start + length], weight[:, i : i + 1].float()
        )
    if bias is not None:
        result = result + bias[:, None]
    result = result.to(hidden_states.dtype)
    return F.silu(result) if activation else result


def enable():
    qwen.causal_conv1d_fn = depthwise
