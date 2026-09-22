import numpy as np
import math
from nn.layer import AbstractLayer
from nn.optimizer import SGDOptimizer, AdamOptimizer


class ResidualConv(AbstractLayer):
    def __init__(self, fshape, activation, filter_init, optimizer = AdamOptimizer(), strides=1, pad=1, residual=True):
        self.fshape = fshape
        self.strides = strides
        self.filters = filter_init(self.fshape)
        self.activation = activation
        self.optimizer = optimizer
        self.pad = pad
        # Skip connection on/off
        self.residual = residual

    # 기존 conv layer 코드를 기반으로 padding 및 skip connection이 들어간 residual conv layer를 구현하시오

    def forward(self, inputs):
        print("HGerll")
        s = int((inputs.shape[1] - self.fshape[0]+(2*self.pad)) / self.strides + 1) ## residual을 off해도 돌아가도록 pad 개수 반영
        feature_map = np.zeros((inputs.shape[0], s, s,self.filters.shape[3]))  # feture map 초기화
        # padding
        if self.residual:
            temp_inputs = inputs # skip connection을 위해 inputs 정보를 따로 담아둠
            padding = ((0,0),(self.pad,self.pad),(self.pad,self.pad),(0,0)) # batch, channel 에는 padding X
            pad_inputs = np.pad(inputs,padding,constant_values=0) # padding
            inputs = pad_inputs # inputs 변수에 padding 한 inputs를 저장. on/off 시 둘다 돌아 가기위해 변수명 맞춰줌
        # conv 연산
        for j in range(s):
            for i in range(s):
                feature_map[:, j, i, :] =\
                np.sum(inputs[:, j * self.strides:j * self.strides + self.fshape[0], \
                i * self.strides:i * self.strides + self.fshape[1], :, np.newaxis] * self.filters, axis=(1, 2, 3))
        # skip connection
        if self.residual:
            residual_map = feature_map + temp_inputs # skip connection
            feature_map = residual_map # residual on/off 하도라도 돌아가도록 변수명 맞춰줌
        return (feature_map, self.activation.compute(feature_map))

    def get_activation_grad(self, z, upstream_gradient):
        return upstream_gradient * self.activation.deriv(z)

    # 컴브빽워드 그대로 씀 아직 안바꿨는데 내일 오면여기서 부터 하면됨

    def backward(self, layer_err):
        # layer_err.shape : (50,8,8,64)
        bfmap_shape = (layer_err.shape[1] - 1) * self.strides + self.fshape[0] -2*self.pad# 8
        backwarded_fmap = np.zeros((layer_err.shape[0], bfmap_shape, bfmap_shape, self.fshape[-2])) # (50,8,8,64)
        s = int((backwarded_fmap.shape[1] - self.fshape[0]+2*self.pad) / self.strides + 1)# s : 8
        if self.residual:
            total_layer_err = np.sum(layer_err, axis=(0, 1, 2))# channel에 합쳐버림,(64,)
            total_filter = np.sum(self.filters, axis=3)# channel에 합쳐버림(3,3,64)
            for batch in range(50):
                for channel in range(self.fshape[2]):
                    for i in range(s):
                        for j in range(s):
                            backwarded_fmap[batch, i, j, channel] = np.sum(total_filter[:, :, channel],axis=(0,1))
            return (backwarded_fmap+1)*total_layer_err

        else:  # residual off인경우 baseline 그대로 사용
            for j in range(s):
                for i in range(s):
                    backwarded_fmap[:, j * self.strides:j * self.strides + self.fshape[0],\
                    i * self.strides:i * self.strides + self.fshape[1]] +=\
                    np.sum(self.filters[np.newaxis, ...] * layer_err[:, j:j + 1, i:i + 1, np.newaxis, :], axis=4)
            return backwarded_fmap

    def get_grad(self, inputs, layer_err):
        #input,layer_err shape : (50,8,8,64)
        total_layer_err = np.sum(layer_err, axis=(0, 1, 2)) # upstream gradient, (64,)
        filters_err = np.zeros(self.fshape)
        s = int((inputs.shape[1] - self.fshape[0]+2*self.pad) / self.strides + 1)
        if self.residual:
            padding = ((0,0),(self.pad,self.pad),(self.pad,self.pad),(0,0))
            pad_input = np.pad(inputs,padding,constant_values=0)
            inputs = pad_input
        summed_inputs = np.sum(inputs, axis=0)
        for j in range(s):
            for i in range(s):
                filters_err +=\
                summed_inputs[j  * self.strides:j * self.strides + self.fshape[0], i * self.strides:i * self.strides + self.fshape[1], :, np.newaxis]
        return filters_err * total_layer_err

    def update(self, grad, lr):
        self.filters -= self.optimizer.update(grad, lr)