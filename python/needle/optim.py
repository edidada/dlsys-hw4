"""Optimization module"""
import needle as ndl
import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = params

    def step(self):
        raise NotImplementedError()

    def reset_grad(self):
        for p in self.params:
            p.grad = None

    def clip_grad_norm(self, max_norm=0.25):
        """
        Clips gradient norm of parameters.
        Note: This does not need to be implemented for HW2 and can be skipped.
        """
        ### BEGIN YOUR SOLUTION
        if max_norm < 0:
            raise ValueError("max_norm must be nonnegative")
        squared = sum(float(np.sum(p.grad.numpy().astype(np.float64)**2)) for p in self.params if p.grad is not None)
        norm = np.sqrt(squared)
        if not np.isfinite(norm):
            raise ValueError("nonfinite gradient norm")
        factor = min(1.0, max_norm/(norm+1e-6))
        for parameter in self.params:
            if parameter.grad is not None:
                parameter.grad = (parameter.grad * factor).detach()
        return norm



class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.u = {}
        self.weight_decay = weight_decay

    def step(self):
        ### BEGIN YOUR SOLUTION
        for parameter in self.params:
            if parameter.grad is None:
                continue
            gradient = ndl.Tensor(parameter.grad.numpy().astype(parameter.dtype),
                                  device=parameter.device, dtype=parameter.dtype, requires_grad=False) + self.weight_decay * parameter.data
            velocity = self.momentum * self.u.get(parameter, 0) + (1 - self.momentum) * gradient
            self.u[parameter] = velocity.detach()
            parameter.data = parameter.data - self.lr * self.u[parameter]
        ### END YOUR SOLUTION

        ### END YOUR SOLUTION


class Adam(Optimizer):
    def __init__(
        self,
        params,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    ):
        super().__init__(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0

        self.m = {}
        self.v = {}

    def step(self):
        ### BEGIN YOUR SOLUTION
        self.t += 1
        for parameter in self.params:
            if parameter.grad is None:
                continue
            gradient = ndl.Tensor(parameter.grad.numpy().astype(parameter.dtype),
                                  device=parameter.device, dtype=parameter.dtype, requires_grad=False) + self.weight_decay * parameter.data
            self.m[parameter] = (self.beta1 * self.m.get(parameter, 0)
                                 + (1 - self.beta1) * gradient).detach()
            self.v[parameter] = (self.beta2 * self.v.get(parameter, 0)
                                 + (1 - self.beta2) * (gradient ** 2)).detach()
            mean = self.m[parameter] / (1 - self.beta1 ** self.t)
            variance = self.v[parameter] / (1 - self.beta2 ** self.t)
            parameter.data = parameter.data - self.lr * mean / (variance ** 0.5 + self.eps)
        ### END YOUR SOLUTION

