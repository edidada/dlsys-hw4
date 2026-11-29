"""Operator implementations."""

from numbers import Number
from typing import Optional, List, Tuple, Union

from ..autograd import NDArray
from ..autograd import Op, Tensor, Value, TensorOp
from ..autograd import TensorTuple, TensorTupleOp
import numpy

# NOTE: we will import numpy as the array_api
# as the backend for our computations, this line will change in later homeworks

from ..backend_selection import array_api, BACKEND
from .ops_tuple import *


class EWiseAdd(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a + b

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad, out_grad


def add(a, b):
    return EWiseAdd()(a, b)


class AddScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a + self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return out_grad


def add_scalar(a, scalar):
    return AddScalar(scalar)(a)


class EWiseMul(TensorOp):
    def compute(self, a: NDArray, b: NDArray):
        return a * b

    def gradient(self, out_grad: Tensor, node: Tensor):
        lhs, rhs = node.inputs
        return out_grad * rhs, out_grad * lhs


def multiply(a, b):
    return EWiseMul()(a, b)


class MulScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a: NDArray):
        return a * self.scalar

    def gradient(self, out_grad: Tensor, node: Tensor):
        return (out_grad * self.scalar,)


def mul_scalar(a, scalar):
    return MulScalar(scalar)(a)


class EWisePow(TensorOp):
    """Op to element-wise raise a tensor to a power."""

    def compute(self, a: NDArray, b: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION


def power(a, b):
    return EWisePow()(a, b)


class PowerScalar(TensorOp):
    """Op raise a tensor to an (integer) power."""

    def __init__(self, scalar: int):
        self.scalar = scalar

    def compute(self, a: NDArray) -> NDArray:
        ### BEGIN YOUR SOLUTION
        return a ** self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        if self.scalar == 0:
            return out_grad * 0
        return out_grad * self.scalar * power_scalar(node.inputs[0], self.scalar - 1)
        ### END YOUR SOLUTION


def power_scalar(a, scalar):
    return PowerScalar(scalar)(a)


class EWiseDiv(TensorOp):
    """Op to element-wise divide two nodes."""

    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a / b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        return out_grad / b, -out_grad * a / (b ** 2)
        ### END YOUR SOLUTION


def divide(a, b):
    return EWiseDiv()(a, b)


class DivScalar(TensorOp):
    def __init__(self, scalar):
        self.scalar = scalar

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a / self.scalar
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad / self.scalar
        ### END YOUR SOLUTION


def divide_scalar(a, scalar):
    return DivScalar(scalar)(a)


class Transpose(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        axes = list(range(len(a.shape)))
        i, j = self.axes if self.axes is not None else (-2, -1)
        axes[i], axes[j] = axes[j], axes[i]
        return a.permute(tuple(axes))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return transpose(out_grad, self.axes)
        ### END YOUR SOLUTION


def transpose(a, axes=None):
    return Transpose(axes)(a)


class Reshape(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.compact().reshape(self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return reshape(out_grad, node.inputs[0].shape)
        ### END YOUR SOLUTION


def reshape(a, shape):
    return Reshape(shape)(a)


class BroadcastTo(TensorOp):
    def __init__(self, shape):
        self.shape = shape

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        shape = (1,) * (len(self.shape) - len(a.shape)) + a.shape
        return a.compact().reshape(shape).broadcast_to(self.shape)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return _sum_to_shape(out_grad, node.inputs[0].shape)
        ### END YOUR SOLUTION


def broadcast_to(a, shape):
    return BroadcastTo(shape)(a)


class Summation(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        axes = tuple(range(len(a.shape))) if self.axes is None else ((self.axes,) if isinstance(self.axes, int) else tuple(self.axes))
        axes = tuple(axis % len(a.shape) for axis in axes)
        for axis in sorted(set(axes), reverse=True):
            a = a.sum(axis=axis)
        return a
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        shape = node.inputs[0].shape
        axes = self.axes
        if axes is None:
            axes = tuple(range(len(shape)))
        elif isinstance(axes, int):
            axes = (axes,)
        axes = tuple(axis % len(shape) for axis in axes)
        reduced_shape = tuple(1 if i in axes else size for i, size in enumerate(shape))
        return broadcast_to(reshape(out_grad, reduced_shape), shape)
        ### END YOUR SOLUTION


def summation(a, axes=None):
    return Summation(axes)(a)


class MatMul(TensorOp):
    def compute(self, a, b):
        ### BEGIN YOUR SOLUTION
        return a @ b
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        a, b = node.inputs
        return (_sum_to_shape(matmul(out_grad, transpose(b)), a.shape),
                _sum_to_shape(matmul(transpose(a), out_grad), b.shape))
        ### END YOUR SOLUTION


def matmul(a, b):
    return MatMul()(a, b)


class Negate(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return -a
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return -out_grad
        ### END YOUR SOLUTION


def negate(a):
    return Negate()(a)


class Log(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.log(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad / node.inputs[0]
        ### END YOUR SOLUTION


def log(a):
    return Log()(a)


class Exp(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.exp(a)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * exp(node.inputs[0])
        ### END YOUR SOLUTION


def exp(a):
    return Exp()(a)


class ReLU(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return array_api.maximum(a, 0)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        mask = Tensor(node.inputs[0].realize_cached_data() > 0,
                      device=out_grad.device, dtype=out_grad.dtype, requires_grad=False)
        return out_grad * mask
        ### END YOUR SOLUTION


def relu(a):
    return ReLU()(a)


class Tanh(TensorOp):
    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.tanh()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return out_grad * (-(node * node) + 1)
        ### END YOUR SOLUTION


def tanh(a):
    return Tanh()(a)


class Stack(TensorOp):
    def __init__(self, axis: int):
        """
        Concatenates a sequence of arrays along a new dimension.
        Parameters:
        axis - dimension to concatenate along
        All arrays need to be of the same size.
        """
        self.axis = axis

    def compute(self, args: TensorTuple) -> Tensor:
        ### BEGIN YOUR SOLUTION
        axis = self.axis % (len(args[0].shape) + 1)
        shape = list(args[0].shape)
        shape.insert(axis, len(args))
        out = array_api.empty(tuple(shape), device=args[0].device)
        for i, value in enumerate(args):
            if value.shape != args[0].shape:
                raise ValueError("stack requires equal shapes")
            index = tuple(slice(i, i+1) if d == axis else slice(None) for d in range(len(shape)))
            out[index] = value.compact().reshape(tuple(1 if d == axis else shape[d] for d in range(len(shape))))
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return split(out_grad, self.axis)
        ### END YOUR SOLUTION


def stack(args, axis):
    return Stack(axis)(make_tuple(*args))


class Split(TensorTupleOp):
    def __init__(self, axis: int):
        """
        Splits a tensor along an axis into a tuple of tensors.
        (The "inverse" of Stack)
        Parameters:
        axis - dimension to split
        """
        self.axis = axis

    def compute(self, A):
        ### BEGIN YOUR SOLUTION
        axis = self.axis % len(A.shape)
        shape = tuple(size for d, size in enumerate(A.shape) if d != axis)
        return tuple(A[tuple(slice(i,i+1) if d == axis else slice(None) for d in range(len(A.shape)))].compact().reshape(shape)
                     for i in range(A.shape[axis]))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return stack(out_grad, self.axis)
        ### END YOUR SOLUTION


def split(a, axis):
    return Split(axis)(a)


class Flip(TensorOp):
    def __init__(self, axes: Optional[tuple] = None):
        self.axes = axes

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        return a.flip(self.axes)
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return flip(out_grad, self.axes)
        ### END YOUR SOLUTION


def flip(a, axes):
    return Flip(axes)(a)


class Dilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        if self.dilation < 0:
            raise ValueError("dilation must be nonnegative")
        axes = tuple(axis % len(a.shape) for axis in self.axes)
        factor = self.dilation + 1
        shape = tuple(size * factor if axis in axes else size for axis, size in enumerate(a.shape))
        out = array_api.full(shape, 0, device=a.device)
        index = tuple(slice(0, size, factor if axis in axes else 1) for axis, size in enumerate(shape))
        out[index] = a
        return out
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        return undilate(out_grad, self.axes, self.dilation)
        ### END YOUR SOLUTION


def dilate(a, axes, dilation):
    return Dilate(axes, dilation)(a)


class UnDilate(TensorOp):
    def __init__(self, axes: tuple, dilation: int):
        self.axes = axes
        self.dilation = dilation

    def compute(self, a):
        ### BEGIN YOUR SOLUTION
        axes = tuple(axis % len(a.shape) for axis in self.axes)
        return a[tuple(slice(0, size, self.dilation + 1 if axis in axes else 1)
                       for axis, size in enumerate(a.shape))].compact()
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        expanded = dilate(out_grad, self.axes, self.dilation)
        return _Slice(tuple(slice(0, size) for size in node.inputs[0].shape))(expanded)
        ### END YOUR SOLUTION


def undilate(a, axes, dilation):
    return UnDilate(axes, dilation)(a)


class Conv(TensorOp):
    def __init__(self, stride: Optional[int] = 1, padding: Optional[int] = 0):
        self.stride = stride
        self.padding = padding

    def compute(self, A, B):
        ### BEGIN YOUR SOLUTION
        if len(A.shape) != 4 or len(B.shape) != 4 or A.shape[3] != B.shape[2]:
            raise ValueError("conv requires NHWC input and HWIO kernel")
        ph, pw = (self.padding, self.padding) if isinstance(self.padding, int) else self.padding
        if self.stride <= 0 or ph < 0 or pw < 0:
            raise ValueError("invalid convolution stride or padding")
        A = A.pad(((0,0),(ph,ph),(pw,pw),(0,0)))
        n, height, width, channels = A.shape
        kh, kw, _, outputs = B.shape
        oh, ow = (height-kh)//self.stride+1, (width-kw)//self.stride+1
        if oh <= 0 or ow <= 0:
            raise ValueError("kernel larger than padded input")
        ns, hs, ws, cs = A.strides
        patches = A.as_strided((n,oh,ow,kh,kw,channels),
                               (ns,hs*self.stride,ws*self.stride,hs,ws,cs)).compact()
        return (patches.reshape((n*oh*ow, kh*kw*channels)) @
                B.compact().reshape((kh*kw*channels, outputs))).reshape((n,oh,ow,outputs))
        ### END YOUR SOLUTION

    def gradient(self, out_grad, node):
        ### BEGIN YOUR SOLUTION
        A, B = node.inputs
        n, height, width, channels = A.shape
        kh, kw, _, outputs = B.shape
        ph, pw = (self.padding, self.padding) if isinstance(self.padding, int) else self.padding
        expanded = dilate(out_grad, (1,2), self.stride-1) if self.stride > 1 else out_grad
        gh = (out_grad.shape[1]-1)*self.stride+1
        gw = (out_grad.shape[2]-1)*self.stride+1
        expanded = _Slice((slice(0,n),slice(0,gh),slice(0,gw),slice(0,outputs)))(expanded)
        flipped = transpose(flip(B, (0,1)), (2,3))
        full = Conv(1, (kh-1,kw-1))(expanded, flipped)
        remh, remw = height+2*ph-full.shape[1], width+2*pw-full.shape[2]
        full = _Pad(((0,0),(0,remh),(0,remw),(0,0)))(full)
        grad_a = _Slice((slice(0,n),slice(ph,ph+height),slice(pw,pw+width),slice(0,channels)))(full)
        padded = _Pad(((0,0),(ph,ph),(pw,pw),(0,0)))(A)
        left = transpose(padded, (0,3))
        right = transpose(transpose(expanded, (0,1)), (1,2))
        raw = Conv(1,0)(left, right)
        raw = _Slice((slice(0,channels),slice(0,kh),slice(0,kw),slice(0,outputs)))(raw)
        grad_b = transpose(transpose(raw, (0,1)), (1,2))
        return grad_a, grad_b
        ### END YOUR SOLUTION


def conv(a, b, stride=1, padding=1):
    return Conv(stride, padding)(a, b)



def _sum_to_shape(gradient, shape):
    """Undo broadcasting using differentiable tensor operations."""
    padding = len(gradient.shape) - len(shape)
    axes = tuple(range(padding)) + tuple(
        padding + i for i, size in enumerate(shape)
        if size == 1 and gradient.shape[padding + i] != 1)
    if axes:
        gradient = summation(gradient, axes)
    return reshape(gradient, shape)


class _Slice(TensorOp):
    """Contiguous slicing with a differentiable zero-padding adjoint."""
    def __init__(self, slices):
        self.slices = slices

    def compute(self, a):
        return a[self.slices].compact()

    def gradient(self, out_grad, node):
        pads = tuple((sl.start, size-sl.stop) for sl, size in zip(self.slices, node.inputs[0].shape))
        return _Pad(pads)(out_grad)


class _Pad(TensorOp):
    def __init__(self, pads):
        self.pads = pads

    def compute(self, a):
        return a.pad(self.pads)

    def gradient(self, out_grad, node):
        slices = tuple(slice(left, left+size) for (left, right), size in zip(self.pads, node.inputs[0].shape))
        return _Slice(slices)(out_grad)
