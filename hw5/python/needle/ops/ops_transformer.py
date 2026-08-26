"""Operator implementations for Transformer building blocks."""

from typing import Optional

from ..autograd import Tensor
from .ops_mathematic import *
from .ops_logarithmic import *


def batch_matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    Batched matrix multiplication.

    a: Tensor of shape (*batch_dims, m, k)
    b: Tensor of shape (*batch_dims, k, n)
    Returns: Tensor of shape (*batch_dims, m, n)
    """
    ### BEGIN YOUR SOLUTION
    batch_dims = a.shape[:-2]
    m, k = a.shape[-2:]
    k2, n = b.shape[-2:]
    assert k == k2, "inner dimensions must match"
    assert b.shape[:-2] == batch_dims, "batch dimensions must match"

    B = 1
    for d in batch_dims:
        B *= d

    a_folded = a.reshape((B, m, k))
    b_folded = b.reshape((B, k, n))

    a_slices = split(a_folded, axis=0)
    b_slices = split(b_folded, axis=0)

    results = [ai @ bi for ai, bi in zip(a_slices, b_slices)]

    out = stack(results, axis=0)
    return out.reshape(batch_dims + (m, n))
    ### END YOUR SOLUTION


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """
    Numerically-stable softmax along the given axis.
    """
    ### BEGIN YOUR SOLUTION
    axis = axis if axis >= 0 else len(x.shape) + axis

    keepdims_shape = list(x.shape)
    keepdims_shape[axis] = 1
    keepdims_shape = tuple(keepdims_shape)

    max_x = Tensor(x.realize_cached_data().max(axis=axis, keepdims=True), device=x.device, dtype=x.dtype)
    max_x = max_x.broadcast_to(x.shape)

    exp_x = exp(x - max_x)
    sum_exp = exp_x.sum(axes=axis).reshape(keepdims_shape).broadcast_to(x.shape)

    return exp_x / sum_exp
    ### END YOUR SOLUTION
