import numpy as np
import math
import matplotlib.pyplot as plt
from nn.layer import AbstractLayer
from nn.optimizer import SGDOptimizer, AdamOptimizer


class Conv(AbstractLayer):
    def __init__(self, fshape, activation, filter_init, optimizer = AdamOptimizer(), strides=1, pad=0):
        self.fshape = fshape
        self.strides = strides
        self.filters = filter_init(self.fshape)
        self.activation = activation
        self.optimizer = optimizer

    def forward(self, inputs):
        # inputs shape : (50,28,28,1)
        # (이미지 크기 - 필터크기 / stride) +1
        s = int((inputs.shape[1] - self.fshape[0]) / self.strides + 1) # 한 필터에 대해 output 크기

        # featurmap shape : (50,23,23,8)
        feature_map = np.zeros((inputs.shape[0], s, s, self.fshape[-1])) # shape : (batch_size , s,s, filter 개수)
        # self.stride = 1 , self.fshape = (6,6,1,8)
        for j in range(s):
            for i in range(s):   # 배치 전체  ,  ( 0부터   filter세로 크키만큼 ) ( 0부터    filter 세로크기만큼 )       채널전체    브로드캐스팅하려고 하나 newaxis결과저장 하나더  output개수만큼 자동생성     filter 가로,세로,채널
                feature_map[:, j, i, :] = np.sum(inputs[:, j * self.strides  :  j * self.strides + self.fshape[0] , i * self.strides  :  i * self.strides + self.fshape[1], :, np.newaxis] * self.filters, axis=(1, 2, 3))
        return (feature_map, self.activation.compute(feature_map))

    def get_activation_grad(self, z, upstream_gradient):
        return upstream_gradient * self.activation.deriv(z)

    def backward(self, layer_err):
        bfmap_shape = (layer_err.shape[1] - 1) * self.strides + self.fshape[0] # 12
        backwarded_fmap = np.zeros((layer_err.shape[0], bfmap_shape, bfmap_shape, self.fshape[-2])) # (50,12,12,16)
        s = int((backwarded_fmap.shape[1] - self.fshape[0]) / self.strides + 1)
        for j in range(s):
            for i in range(s):
                backwarded_fmap[:, j * self.strides:j  * self.strides + self.fshape[0], i * self.strides:i * self.strides + self.fshape[1]] += \
                np.sum(self.filters[np.newaxis, ...] * layer_err[:, j:j+1, i:i+1, np.newaxis, :], axis=4)
        a = backwarded_fmap
        return backwarded_fmap

    def get_grad(self, inputs, layer_err):
        total_layer_err = np.sum(layer_err, axis=(0, 1, 2)) # upstream gradient
        filters_err = np.zeros(self.fshape)
        s = int((inputs.shape[1] - self.fshape[0]) / self.strides + 1)
        summed_inputs = np.sum(inputs, axis=0)
        for j in range(s):
            for i in range(s):
                filters_err += summed_inputs[j  * self.strides:j * self.strides + self.fshape[0], i * self.strides:i * self.strides + self.fshape[1], :, np.newaxis]
        return filters_err * total_layer_err

    def update(self, grad, lr):
        self.filters -= self.optimizer.update(grad, lr)