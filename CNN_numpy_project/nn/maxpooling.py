import numpy as np
from nn.layer import AbstractLayer

class MaxPooling(AbstractLayer):
    def __init__(self, pshape, strides=2):
        self.pshape = pshape  # pooling shape (height * width)
        self.strides = strides
        self.cached_data = [] # list인거 활용
        self.pooling_index = None # 인덱스 저장할 공간 미리 만들어둠

    def forward(self, inputs):
        # input shape : 50, 24, 24, 8
        s = int((inputs.shape[1]//self.pshape[0])) # 12
        pooling_map = np.zeros((inputs.shape[0],s,s,inputs.shape[3]))   # pooling_map shape : (50,12,12,8)
        self.pooling_index = np.zeros_like(pooling_map) # 어디서 왔는지 인덱스 저장해두기 위함
        ## 이건 반복문 두개만 쓸 경우
        # for i in range(s):
        #     for j in range(s):
        #         pooling_map[:,i,j,:] = np.max(inputs[:,i*self.strides:i*self.strides+self.pshape[0],j*self.strides:j*self.strides+self.pshape[1],:],axis=(1,2))

        # 이건 반복문 4개 쓸 경우
        for batch in range(inputs.shape[0]):
            for channel in range(inputs.shape[3]):
                for i in range(s):
                    for j in range(s):
                        pooling_map[batch,i,j,channel] = np.max(inputs[batch,i*self.strides:i*self.strides+self.pshape[0],
                                                                j*self.strides:j*self.strides+self.pshape[1],channel])

                        self.pooling_index[batch,i,j,channel] = np.argmax(inputs[batch,i*self.strides:i*self.strides+self.pshape[0],
                                                                     j*self.strides:j*self.strides+self.pshape[1],channel])
        #
        # b= self.pooling_index[5,:,:,0]
        # bb = pooling_map[5,:,:,0]
        # bbb = inputs[5,:,:,0]
        return pooling_map,pooling_map


    def get_activation_grad(self, z, upstream_gradient):
        return upstream_gradient

    def backward(self, layer_err):
        #layer_err.shape : (50,4,4,32)
        bpmap_shape = (layer_err.shape[1] - 1) * self.strides + self.pshape[0]  # 8
        backwarded_pmap = np.zeros((layer_err.shape[0], bpmap_shape, bpmap_shape, layer_err.shape[3]))  # (50,8,8,32)
        s = int((backwarded_pmap.shape[1] - self.pshape[0]) / self.strides + 1) # 4
        for batch in range(layer_err.shape[0]): # batch 수 만큼 순회
            for channel in range(layer_err.shape[3]): # channel 수 만큼 순회
                one_result = []  # save_vertical에 쌓인거 하나씩 vstack 해서 backwarde_map 완성
                save_vertical=[] # 밑에서 reshape한 거를 순서대로 저장
                for i in range(s):
                    lst = []# 밑에서 reshape한 거를 lst에 쌓음
                    for j in range(s):
                        make_zeros_1d = np.zeros(self.pshape[0]*self.pshape[1])# [0,0,0,0]
                        make_zeros_1d[int(self.pooling_index[batch,i,j,channel])] = layer_err[batch, i, j, channel]

                        reshape_2d = make_zeros_1d.reshape(self.pshape[0],self.pshape[1])#2,2로 reshape
                        lst.append(reshape_2d) #lst에 가로 방향으로 쌓아줌
                    save_vertical.append(np.hstack(lst)) # lst에 쌓인걸 다시 save_vertical에 차곡차곡 쌓아줌
                one_result.append(np.vstack(save_vertical)) # 하나의 backwarded_pmap완성된걸 one reult에 넣어줌
                backwarded_pmap[batch,:,:,channel] = one_result.pop() # backwarded_pmap에 저장
        return backwarded_pmap



    def get_grad(self, inputs, layer_err):
        return 0.

    def update(self, grad, lr):
        pass


    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################