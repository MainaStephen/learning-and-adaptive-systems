# Import required libraries
from sklearn.datasets import fetch_openml       # Load MNIST dataset
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier  # Simple classifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load MNIST Dataset
# -----------------------------
# MNIST contains images of digits (0–9)
mnist = fetch_openml('mnist_784', version=1)

X = mnist.data      # Pixel values (features)
y = mnist.target    # Digit labels (0–9)

# Convert labels from string to integer
y = y.astype(int)

# -----------------------------
# Step 2: Normalize Data
# -----------------------------
# Scale pixel values from 0–255 to 0–1
X = X / 255.0

# -----------------------------
# Step 3: Split Data
# -----------------------------
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Train Model
# -----------------------------
# Use K-Nearest Neighbors (simple algorithm)
model = KNeighborsClassifier(n_neighbors=3)

# Fit model to training data
model.fit(X_train, y_train)

# -----------------------------
# Step 5: Test Model
# -----------------------------
# Predict digits for test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Test Accuracy:", accuracy)

# -----------------------------
# Step 6: Display Result
# -----------------------------
# Show one test image and prediction
sample_image = X_test.iloc[0].values.reshape(28, 28)

plt.imshow(sample_image, cmap='gray')
plt.title(f"Predicted: {y_pred[0]}, Actual: {y_test.iloc[0]}")
plt.show()
