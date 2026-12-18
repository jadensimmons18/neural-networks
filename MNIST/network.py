import numpy as np
from data import load_data


class Network:

    def __init__(self, input_size, hidden_size, output_size):
        
        # list of weights for the first layer w1 (initialized randomly)
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        # List of 128 biases for each neuron in the hidden layer(initialized to 0)
        self.b1 = np.zeros(hidden_size)
        # List of weights for the second layer w2 (initialized randommly)
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        # List of 10 biases for the output layer
        self.b2 = np.zeros(output_size)

    def forward(self, x):
        hidden_layer = np.dot(x, self.W1) + self.b1
        hidden_layer = np.maximum(0, hidden_layer) # For each number in the array keep whichevers bigger 0 or the neurons number (ReLU)
        output_layer = np.dot(hidden_layer, self.W2) + self.b2
        
        return self.softmax(output_layer)

    def softmax(self, output_layer):
        exps = np.exp(output_layer)
        probs = exps / np.sum(exps)

        return probs
    
    def loss(self, probs, correct_label):
        return -np.log(probs[correct_label])

    def backward(self, correct_label, probs):
        one_hot_list = np.zeros(10)
        one_hot_list[correct_label] = 1

        error = one_hot_list - probs




    
        
        

if __name__ == "__main__":
    network = Network(784, 128, 10)
    train_images, train_labels, test_images, test_labels = load_data()
    #print(train_images.shape)
    out = network.forward(train_images[0])
    print(network.loss(out, train_labels[0]))

