import numpy as np

# Activation function (ReLU)
def relu(x):
    return np.maximum(0, x)

# Derivative
def relu_derivative(x):
    return (x > 0).astype(float)

# Initialize weights + biases (added biases)
np.random.seed(0)
W1 = np.random.randn(2, 3)
b1 = np.zeros((1, 3))

W2 = np.random.randn(3, 1)
b2 = np.zeros((1, 1))

# Sample input (X) and output (y)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

# Training loop
for epoch in range(1000):
    # Forward pass
    Z1 = np.dot(X, W1) + b1
    A1 = relu(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = 1 / (1 + np.exp(-Z2))  # Sigmoid output
    
    # Compute error
    error = y - A2
    
    # Backpropagation
    dZ2 = error * (A2 * (1 - A2))
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    
    dZ1 = np.dot(dZ2, W2.T) * relu_derivative(Z1)
    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    
    # Update weights
    W1 += dW1 * 0.01
    b1 += db1 * 0.01

    W2 += dW2 * 0.01
    b2 += db2 * 0.01

    # Print progress (added)
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Error: {np.mean(np.abs(error))}")


print("\nFinal predictions:")
print(A2)

print("\nRounded:")
print(np.round(A2))
