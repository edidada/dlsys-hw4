from typing import Optional, Any, Union
from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp

from .ops_mathematic import *

from ..backend_selection import array_api, BACKEND 

class LogSoftmax(TensorOp):
    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        maximum = Z.max(axis=1, keepdims=True)
        shifted = Z - maximum.broadcast_to(Z.shape)
        normalizer = shifted.exp().sum(axis=1, keepdims=True).log()
        return shifted - normalizer.broadcast_to(Z.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        totals = summation(out_grad, axes=(1,))
        totals = broadcast_to(reshape(totals, (out_grad.shape[0], 1)), out_grad.shape)
        return out_grad - exp(node) * totals
        ### END YOUR SOLUTION


def logsoftmax(a: Tensor) -> Tensor:
    return LogSoftmax()(a)


class LogSumExp(TensorOp):
    def __init__(self, axes: Optional[tuple] = None) -> None:
        self.axes = axes

    def compute(self, Z: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        axes = tuple(range(len(Z.shape))) if self.axes is None else ((self.axes,) if isinstance(self.axes, int) else tuple(self.axes))
        axes = tuple(axis % len(Z.shape) for axis in axes)
        maximum = Z
        for axis in axes:
            maximum = maximum.max(axis=axis, keepdims=True)
        shifted = (Z - maximum.broadcast_to(Z.shape)).exp()
        for axis in sorted(set(axes), reverse=True):
            shifted = shifted.sum(axis=axis)
        return shifted.log() + maximum.compact().reshape(shifted.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad: Tensor, node: Tensor):
        ### BEGIN YOUR SOLUTION
        Z = node.inputs[0]
        axes = self.axes
        if axes is None:
            axes = tuple(range(len(Z.shape)))
        elif isinstance(axes, int):
            axes = (axes,)
        axes = tuple(axis % len(Z.shape) for axis in axes)
        shape = tuple(1 if i in axes else size for i, size in enumerate(Z.shape))
        output = broadcast_to(reshape(node, shape), Z.shape)
        adjoint = broadcast_to(reshape(out_grad, shape), Z.shape)
        return adjoint * exp(Z - output)
        ### END YOUR SOLUTION


def logsumexp(a: Tensor, axes: Optional[tuple] = None) -> Tensor:
    return LogSumExp(axes=axes)(a)