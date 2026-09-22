import numpy as np

class SGDOptimizer():
    def __init__(self):
        pass

    def update(self, dx, lr = 0.001):
        update_value = dx * lr
        return update_value




class AdamOptimizer():
    def __init__(self):
        # parameters for Adam
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.m = 0.0
        self.v = 0.0
        self.eps = 1e-8
        self.t = 1
        self.first_moment = 0
        self.second_moment = 0


    def update(self, dx, lr = 0.001):
        self.first_moment = self.beta1* self.first_moment + (1 - self.beta1) * dx
        self.second_moment = self.beta2 * self.second_moment + (1 - self.beta2) * dx * dx
        self.m = self.first_moment / (1 - self.beta1**self.t)
        self.v = self.second_moment / (1 - self.beta2**self.t)
        self.t += 1
        update_value = lr * self.m / (np.sqrt(self.v)+self.eps)
        return update_value


class MomentumSGDOptimizer():
    def __init__(self):
        # parameters for Adam
        self.beta = 0.9
        self.v = 0

    def update(self, dx, lr = 0.001):
        """
        A implementation of the Momentum SGD optimizer.

        Input:
        - dx: gradient of the target weight
        - lr: learning rate

        Returns a tuple of:
        - out: update_value
        """
        ###########################################################################
        # TODO: Implement the Momentum SGD optimizer                              #
        ###########################################################################

        update_value = None

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        ###########################################################################
        #                             END OF YOUR CODE                            #
        ###########################################################################
        return update_value
