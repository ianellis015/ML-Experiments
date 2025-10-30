import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1. Create the data
# ---------------------------
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9])          # hours studied
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])          # 0 = failed, 1 = passed

# ---------------------------
# 2. Define the sigmoid function
# ---------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ---------------------------
# 3. Initialize parameters
# ---------------------------
b0 = 0.0
b1 = 0.0
learning_rate = 0.1
epochs = 1000

# ---------------------------
# 4. Training loop (Gradient Descent)
# ---------------------------
for _ in range(epochs):
    z = b0 + b1 * x
    # on first iteration,  sigmoid function is activated.
    # at z = 0, p = 0.5, a natural first guess, 50/50 chance.
    p = sigmoid(z)
    
    # Compute gradients
    # Now the model starts learning
    # converts linear scores into probabilities
    db0 = np.mean(p - y) # These are the partial derivatives of the loss function with respect to each parameter.
    db1 = np.mean((p - y) * x) # They measure how much error changes when you adjust each parameter slightly.
    
    # Update parameters
    b0 -= learning_rate * db0
    b1 -= learning_rate * db1

# ---------------------------
# 5. Results
# ---------------------------
print(f"Trained parameters: b0 = {b0:.3f}, b1 = {b1:.3f}")

# Predicted probabilities for plotting
x_plot = np.linspace(0, 10, 100)
p_plot = sigmoid(b0 + b1 * x_plot)

# ---------------------------
# 6. Visualization
# ---------------------------
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='red', label='Training Data (Pass/Fail)')
plt.plot(x_plot, p_plot, label='Learned Sigmoid Curve', color='blue')
plt.xlabel('Hours Studied')
plt.ylabel('Probability of Passing')
plt.title('Logistic Regression: Probability of Passing vs Hours Studied')
plt.legend()
plt.grid(True)
plt.show()