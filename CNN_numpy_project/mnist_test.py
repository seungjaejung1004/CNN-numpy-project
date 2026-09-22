import numpy as np

from nn.maxpooling import MaxPooling
from nn.network import Network
import random
from nn.flatten import Flatten
from PIL import Image
from nn.conv import Conv
from nn.fullyconnected import FullyConnected
from nn.activation import sigmoid, relu, mse, linear, cross_entropy
from nn.optimizer import AdamOptimizer, SGDOptimizer
import mnist_loader
from matplotlib import pyplot as plt
import matplotlib.image as img

from nn.residual_conv import ResidualConv


def accuracy(net, X, Y):
    a = (np.argmax(cross_entropy._softmax(net.forward(X)), axis=1) == np.argmax(Y, axis=1))
    return np.sum(a) / float(X.shape[0]) * 100.

def one_hot(x, size):
    a = np.zeros((x.shape[0], size))
    a[np.arange(x.shape[0]), x] = 1.
    return a


if __name__ == '__main__':
    # # 심플 MLP 예제
    # lr = 0.01
    # layers = [
    #     Flatten((28, 28, 1)), # fully connected 전에 입력을 1차원으로 만들어주는 flatten() 삽입
    #     FullyConnected((28*28, 100), activation=relu, optimizer = SGDOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp)),
    #     FullyConnected((100, 50), activation=relu, optimizer = SGDOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp) ),
    #     FullyConnected((50, 10), activation=linear, optimizer = SGDOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp))
    # ]

    # # # CNN 예제
    # lr = 0.001
    # layers = [
    #     Conv((6, 6, 1, 16), strides=2, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (6*6*1))),
    #     # output shape : 50,12,12,16
    #     Conv((6, 6, 16, 32), strides=2, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp:  np.random.normal(size=shp) * np.sqrt(2.0 / (6*6*16))),
    #     # output shape : 50,4,4,32
    #     Flatten((4, 4, 32)),
    #     # output shape : 50,512
    #     FullyConnected((4*4*32, 10), activation=linear,
    #                    optimizer = AdamOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (4*4*32))),
    #     # output shape : 50, 10
    # ]

    # # MaxPooling layers
    # lr = 0.001
    # layers = [
    #     Conv((3, 3, 1, 16), strides=1, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (3*3*1))),
    #     # output shape : 26,26,16
    #     Conv((3, 3, 16, 32), strides=1, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp:  np.random.normal(size=shp) * np.sqrt(2.0 / (3*3*16))),
    #     # output shape : 24,24,32
    #     MaxPooling((2, 2)),
    #     # output shape : 12,12,32
    #     Conv((3, 3, 32, 64), strides=1, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (3*3*32))),
    #     # output shape : 10,10,64
    #     Conv((3, 3, 64, 128), strides=1, activation=relu, optimizer=AdamOptimizer(),
    #          filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (3 * 3 * 64))),
    #     # output shape : 8,8,128
    #     MaxPooling((2, 2)),
    #     # output shape : 4,4,128
    #     Flatten((4, 4, 128)),
    #     # output shape : 576
    #     FullyConnected((4*4*128, 256), activation=relu,
    #                    optimizer = AdamOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (4*4*128))),
    #     # output shape : 256
    #     FullyConnected((256, 10), activation=linear,
    #                    optimizer = AdamOptimizer(),
    #                    weight_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (256.)))
    #     # output shape : 10
    # ]
    lr = 0.001
    layers = [
        # input shape : 50,28,28,1
        ResidualConv((5, 5, 1, 32), strides=1, activation=relu, optimizer=AdamOptimizer(),pad=0,
             filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (5*5*1)),residual=False),
        # output shape : 50,24,24,32
        ResidualConv((3, 3, 32, 32), strides=1, activation=relu, optimizer=AdamOptimizer(), pad=1,
                     filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (3 * 3 * 32)), residual=True),
        # output shape : 50,24,24,32
        MaxPooling((2, 2)),
        # output shape : 50 ,12,12,32
        ResidualConv((5, 5, 32, 64), strides=1, activation=relu, optimizer=AdamOptimizer(), pad=0,
                     filter_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (5 * 5 * 32)), residual=False),
        # output shape : 50 , 8,8,64
        ResidualConv((3, 3, 64, 64), strides=1, activation=relu, optimizer=AdamOptimizer(),pad=1,
             filter_init=lambda shp:  np.random.normal(size=shp) * np.sqrt(2.0 / (3*3*64)),residual=True),
        # output shape : 50,8,8,64
        MaxPooling((2, 2)),
        # output shape : 50,4,4,64
        Flatten((4, 4, 64)),
        # output shape : 50,4*4*64
        FullyConnected((4*4*64, 256), activation=relu,
                       optimizer = AdamOptimizer(),
                       weight_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (4*4*64))),
        # output shape : 50,256
        FullyConnected((256, 10), activation=linear,
                       optimizer = AdamOptimizer(),
                       weight_init=lambda shp: np.random.normal(size=shp) * np.sqrt(2.0 / (256.)))
        # output shape : 50, 10
    ]



    # 네트워크 객체 생성


    net = Network(layers, lr=lr, loss=cross_entropy)
    #################################### 데이터 가져오기 ########################################
    # train_data_X :(50000,784) 28,28말하는 거일듯 , train_data_Y : (50000,) ,v : (10000,784) ,tx : (10000, 784) , ty : (10000,)
    (train_data_X, train_data_Y), v, (tx, ty) = mnist_loader.load_data('./data/mnist.pkl.gz')
    train_data_Y = one_hot(train_data_Y, size=10)  # shape : (50000,10) , 정답 label 50000장이 원핫 벡터로 되어 있음
    ty = one_hot(ty, size=10)  # shape : (10000,10) , 정답 label 10000장이 원핫 벡터로 들어 있음
    train_data_X = np.reshape(train_data_X,
                              [-1, 28, 28, 1])  # shape : (50000,28,28,1) 50000장이 28,28 행렬로 되어있음. 흑백이라 채널차원은 1임
    tx = np.reshape(tx, [-1, 28, 28, 1])  # shpae: (10000,28,28,1) 10000 장이 28,28 행렬로 되어있음. 흑백이라 채널 차원은 1임

    ###########################################################################
    # TODO: 네트워크 학습  (필요에 따라 내용을 수정후 레포트 작성)
    ###########################################################################
    loss = []
    total_iter = 1
    batch_size = 50
    epoch_count = 1


    # 원래대로 학습 10epoch 시킴
    for iter in range(total_iter):
        shuffled_index = np.random.permutation(train_data_X.shape[0]) # 0~50000숫자가 인덱스로 무작위로 있음

        batch_train_X = train_data_X[shuffled_index[:batch_size]] # shape : (batch_size , 28,28,1) , 배치크기 만큼 보냄
        batch_train_Y = train_data_Y[shuffled_index[:batch_size]] # shape : (batch_size , 10) , 배치크기 만큼 정답 label 보냄

        net.train_step((batch_train_X, batch_train_Y)) # tuple 형식으로 보냄
        loss.append(np.sum(cross_entropy.compute(net.forward(batch_train_X), batch_train_Y)))

        if iter % 1000 == 0 and iter > 1:
            print('Calculate accuracy over all test set (epoch : %d)'%epoch_count)
            print('Accuracy over all test set %f' % accuracy(net, tx, ty))
            epoch_count += 1
        elif iter % 10 == 0:
            print('Iteration: %d, loss : %f' % (iter, loss[-1]))

    '''
    #visualization
    # 10epoch 학습 후 추가적으로 하나의 배치를 새로운 함수로 보냄
    shuffled_index = np.random.permutation(train_data_X.shape[0])
    batch_train_X = train_data_X[shuffled_index[:batch_size]]
    visual_feature_map , visual_filters = net.one_layer_forward(batch_train_X)
    # feature map을 시각화 하는 부분
    for f_map in range(visual_feature_map.shape[2]):
        plt.imshow(visual_feature_map[:, :, f_map], cmap='gray')
        plt.show()
    # conv filter를 시각화 하는 부분
    for f in range(visual_filters.shape[3]):
        plt.imshow(visual_filters[:,:,:,f], cmap='gray')
        plt.show()
    '''

    ###########################################################################
    # 마지막 결과 출력
    ###########################################################################
    print('#### 학습 종료 #####')
    print('Calculate accuracy over all test set (시간 소요)')
    test_acc = accuracy(net, tx, ty)
    print('Accuracy over all test set %.2f' % test_acc)

    plt.plot(range(total_iter), loss)
    plt.title('Test accuracy: %.2f' % test_acc)
    plt.ylabel('loss')
    plt.xlabel('iteration')
    plt.legend(['training loss'], loc='upper left')
    plt.show()
