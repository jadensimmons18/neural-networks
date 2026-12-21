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

    def forward(self, X):
        self.X = X
        self.hidden_layer = np.dot(self.X, self.W1) + self.b1
        self.hidden_layer = np.maximum(0, self.hidden_layer) # For each number in the array keep whichevers bigger 0 or the neurons number (ReLU)
        self.output_layer = np.dot(self.hidden_layer, self.W2) + self.b2
        
        self.probs = self.softmax(self.output_layer)

        return self.probs

    def softmax(self, output_layer):
        exps = np.exp(output_layer)
        probs = exps / np.sum(exps)

        return probs

    def loss(self, correct_label):
        return -np.log(self.probs[correct_label]) # Loss value of only the correct answer

    def backward(self, correct_label):
        one_hot_list = np.zeros(10)
        one_hot_list[correct_label] = 1 

        #! (Important) This had me stuck for hours
        # The error is just a list of slopes for score->loss.
        # Meaning if I move the score, how much does the loss move.
        # The hidden layer itself are also slopes but of weight->score.
        # If I move the weight, how much does the score move?
        # Therefore multiplying the two results in the gradient.
        # This is the shortcut for calculating thousands of derivatives

        error = self.probs - one_hot_list

        # Backpropagation using the shortcut
        self.dW2 = np.outer(self.hidden_layer, error) # How much to turn each dial (nudge each weight from H -> Out)
        self.db2 = error

        return error
    
    def update(self, learning_rate):

        # Adjust all weights on hidden -> output
        self.W2 = self.W2 - learning_rate * self.dW2

        # Adjust Biases on output
        self.b2 = self.b2 - learning_rate * self.db2






if __name__ == "__main__":
    
    train_images, train_labels, test_images, test_labels = load_data()
    network = Network(784, 128, 10)
    
    for i in range(20):
        probs = network.forward(train_images[0])
        loss = network.loss(train_labels[0])
        error = network.backward(train_labels[0])
        network.update(0.1)

        print(f"Loss {i}: {loss}")


