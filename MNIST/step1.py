from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt

# Download MNIST (takes a minute the first time)
mnist = fetch_openml('mnist_784', as_frame=False)

images = mnist.data      # the pictures
labels = mnist.target    # the answers

# Look at the very first picture
first_picture = images[0].reshape(28, 28)
print("The answer is:", labels[0])

plt.imshow(first_picture, cmap='gray')
plt.savefig("digit.png")
print("Saved picture to digit.png")