"""The upstream timm helpers, with a torch-only equivalent for portable smoke tests.

DropPath is imported but never used by the published SwinJSCC network.
Initialization does not affect checkpoint inference; strict state loading remains
unchanged. PyTorch's trunc_normal_ uses the same inverse-CDF algorithm as timm.
"""
from collections.abc import Iterable

from torch.nn.init import trunc_normal_


def to_2tuple(value):
    return value if isinstance(value, Iterable) else (value, value)
