import numpy as np
from collections import deque
import matplotlib.pyplot as plt

class Network(object):
    def __init__(self, layers, lr, loss):
        self.layers = layers
        self.loss = loss
        self.lr = lr
    def one_layer_forward(self,mini_batch):
        layer = self.layers[0] # conv layer
        filters = layer.filters # conv layer의 filter
        z,activation = layer.forward(mini_batch)# conv forward그대로 사용. return값이 z값이랑 ReLU 통과한 activation값 두개 나와서 두개로 받음
        activation = activation[0,:,:,:]  # 50개의 mini_batch 중 하나만 반환
        return activation , filters

    def train_step(self, mini_batch):
        mini_batch_inputs, mini_batch_outputs = mini_batch # tuple로 합쳤던 input, output을 다시 나눠줌
        # mini_batch_inputs.shape : (batch_size , 28 , 28 , 1) 이미지를 의미
        # mini_batch_outputs.shape : (batch_size , 10) 정답 label(0~9)

        # 스택 자료구조를 이용한 뉴럴넷 레이어 구조
        # forward pass
        z_stack = deque([mini_batch_inputs]) # deque 공간에 input을 담음
        activation = mini_batch_inputs  # shape : (batch_size,28,28,1)
        for l in self.layers: # Conv(ReLU) > Maxpooling > Flatten > FC(ReLU) > FC(linear)
            z, activation = l.forward(activation)
            z_stack.append(z)
            z_stack.append(activation)

        # calculate loss
        la = z_stack.pop()
        loss_err = self.loss.deriv(la, mini_batch_outputs) # p-z


        # backward pass
        upstream_gradient = loss_err
        grads = deque()

        for l in reversed(self.layers):
            lz = z_stack.pop()
            layer_err = l.get_activation_grad(lz, upstream_gradient)

            la = z_stack.pop()
            grads.append(l.get_grad(la, layer_err))  # weight들 변화에 대해만 담는거임, 즉 x에 대해 편미분
            upstream_gradient = l.backward(layer_err)  # downstream grad
            # 아 여기 중간중간 w1,2,3가 곱해지니까 w1,2,3에 대해 역전파해주네, 그리고그게 upstream
            # 으로 흘러들어가서 다음레이어에 곱해지는거고. ㅇㅋㅇㅋ
        # update step

        for l in self.layers:
            l.update(grads.pop(), self.lr)

        assert len(grads) == 0

    # forward pass
    def forward(self, inputs):
        activation = inputs
        for l in self.layers:
            z, activation = l.forward(activation)
        return activation