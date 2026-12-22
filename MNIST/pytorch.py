import torch
from data import load_data
from torch import nn


def tensor_conversion():
    train_images, train_labels, test_images, test_labels = load_data()

    # Turn them from numpy arrays -> tensors
    train_images = torch.tensor(train_images, dtype=torch.float32) # dtype changes from float64 -> float32
    train_labels = torch.tensor(train_labels)
    test_images = torch.tensor(test_images, dtype=torch.float32)
    test_labels = torch.tensor(test_labels)

    return train_images, train_labels, test_images, test_labels


class Net(nn.Module):

    def __init__(self):
        super().__init__()
        # Initializes all weights and biases randomly
        self.layer1 = nn.Linear(784, 128) # Holds the weights and biases of input -> hidden
        self.layer2 = nn.Linear(128, 10) # Holds the weights and biases of hidden -> output

    def forward(self, x):
        x = self.layer1(x) # Multiply and add input * W1 + b1
        x = torch.relu(x) # 0's negatives in hidden layer
        x = self.layer2(x) # Multiply and add input * W2 + b2
        return x



if __name__ == "__main__":
    train_images, train_labels, test_images, test_labels = tensor_conversion()
    network = Net()
    network.forward(train_images[0])


