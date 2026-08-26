"""The module.
"""
from typing import List, Callable, Any
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Conv(Module):
    """
    Multi-channel 2D convolutional layer
    IMPORTANT: Accepts inputs in NCHW format, outputs also in NCHW format
    Only supports padding=same
    No grouped convolution or dilation
    Only supports square kernels
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(stride, tuple):
            stride = stride[0]
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        ### BEGIN YOUR SOLUTION
        shape = (kernel_size, kernel_size, in_channels, out_channels)
        fan_in = in_channels * kernel_size * kernel_size
        fan_out = out_channels * kernel_size * kernel_size
        self.weight = Parameter(init.kaiming_uniform(fan_in=fan_in, fan_out=fan_out, shape=shape, device=device, dtype=dtype))
        if bias:
            limit = 1/(np.sqrt(in_channels * kernel_size ** 2))
            self.bias = Parameter(init.rand(out_channels, low=-limit, high=limit, device=device, dtype=dtype))
        else:
            self.bias = None
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        x_NHWC = x.transpose((1,3)).transpose((1,2))
        padding = (self.kernel_size - 1) // 2
        out_NHWC = ops.conv(x_NHWC, self.weight, stride=self.stride, padding=padding)
        if self.bias is not None:
            bias = self.bias.reshape((1,1,1,self.out_channels)).broadcast_to(out_NHWC.shape)
            out_NHWC = out_NHWC + bias
        out_NCHW = out_NHWC.transpose((1,3)).transpose((2,3))
        return out_NCHW
        ### END YOUR SOLUTION