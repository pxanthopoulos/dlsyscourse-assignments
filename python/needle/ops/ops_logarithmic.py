from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

import numpy as array_api

class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        shifted_z = Z - array_api.max(Z, axis=1, keepdims=True)
        return shifted_z - array_api.log(array_api.sum(array_api.exp(shifted_z), axis=1, keepdims=True))
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        return out_grad - exp(node) * out_grad.sum(axes=1).reshape((out_grad.shape[0], 1)).broadcast_to(out_grad.shape)
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        max_z = array_api.max(Z, axis=self.axes, keepdims=True)
        return array_api.squeeze(
            array_api.log(array_api.sum(array_api.exp(Z - max_z), axis=self.axes, keepdims=True)) + max_z,
            axis=self.axes,
        )
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]

        if self.axes is None:
            axes = tuple(range(len(Z.shape)))
        elif isinstance(self.axes, int):
            axes = (self.axes,)
        else:
            axes = tuple(self.axes)

        reduced_shape = list(Z.shape)
        for ax in axes:
            reduced_shape[ax] = 1
        reduced_shape = tuple(reduced_shape)

        max_z = Tensor(Z.realize_cached_data().max(axis=self.axes, keepdims=True), device=Z.device).broadcast_to(Z.shape)
        exp_z = exp(Z - max_z)
        softmax_z = exp_z / exp_z.sum(axes=self.axes).reshape(reduced_shape).broadcast_to(Z.shape)
        return out_grad.reshape(reduced_shape).broadcast_to(Z.shape) * softmax_z
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)