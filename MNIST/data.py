from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np

def load_data():
    # Download MNIST
    mnist = fetch_openml('mnist_784', as_frame=False)

    images = mnist.data      # the pictures
    labels = mnist.target    # the answers

    images = images/255.0 # make each pixel value a value between 0-1

    # Split the data into first 60,000 are training and last 10,000 are test
    train_images = images[:60000]
    train_labels = labels[:60000]

    test_images = images[60000:]
    test_labels = labels[60000:]

    return train_images, train_labels, test_images, test_labels



