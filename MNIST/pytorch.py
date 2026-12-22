import torch
from data import load_data
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"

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

    # Moves the network and images to the gpu
    train_images = train_images.to(device)
    train_labels = train_labels.to(device)
    test_images = test_images.to(device)
    test_labels = test_labels.to(device)
    network = Net().to(device)

    loss_fn = nn.CrossEntropyLoss()
    # This does the same as the update method in the numpy version
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1) # SGD = the rule that we made (dial - (learning_rate * gradient))

    train_size = len(train_images)

    
    for epoch in range(20):
        loss_count = 0
        for i in range(0, train_size, 64):
            output_layer = network.forward(train_images[i : i+64]) # train 64 immages at once
            loss = loss_fn(output_layer, train_labels[i : i+64])
            optimizer.zero_grad() # Empties all gradients before next backprop
            loss.backward() # Backpropagation (calculates all gradients)
            optimizer.step() # Runs the update method (makes each weight and bias take a step)
            loss_count += loss
        avg_loss = loss_count / train_size
        print(f"Loss for epoch {epoch}: {avg_loss}")


    with torch.no_grad():
        scores = network.forward(test_images)
        answers = torch.argmax(scores, dim=1)
        correct = (answers == test_labels).sum().item()
        accuracy = correct / len(test_labels) * 100
        print(accuracy)





