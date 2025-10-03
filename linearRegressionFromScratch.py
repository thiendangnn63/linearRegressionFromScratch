import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class LinearRegression:
    def __init__(self, lr, iterations):
        self.lr = lr
        self.iterations = iterations
        self.weight = 0
        self.bias = 0
        self.cost_history = []
    
    def fit(self, x, y):
        for i in range(self.iterations):
            y_pred = x * self.weight + self.bias

            d_weights = (1 / len(x)) * np.sum((y_pred - y) * x)
            d_bias = (1 / len(x)) * np.sum(y_pred - y)

            self.weight = self.weight - (d_weights * self.lr)
            self.bias = self.bias - (d_bias * self.lr)

            cost = (1 / (2 * len(x))) * np.sum((y_pred - y) ** 2)
            print(f"Iteration {i+1}: Cost {cost:.2f}, Weight {self.weight:.2f}, Bias {self.bias:.2f}")
            self.cost_history.append(cost)

    def predict(self, x):
        return x * self.weight + self.bias

data = pd.read_csv('data.csv')

X = data['Years of Experience']
y = data['Salary']

test_split = 0.8
train_size = int(X.shape[0] * test_split)

X_train = X[:train_size]
y_train = y[:train_size]

X_test = X[train_size:]
y_test = y[train_size:]

model = LinearRegression(0.01, 500)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(X_test, y_test, color='blue', label='Data points')
plt.plot(X_test, y_pred, color='red', label='Regression line')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.title('Linear Regression from Scratch')
plt.legend()
plt.show()